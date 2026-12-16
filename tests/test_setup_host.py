"""Exercise the host installer offline. No GPU, network or compiler required."""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pivot import setup_host as setup


class Response(io.BytesIO):
    def __init__(self, data, status=200, **headers):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data)), **headers}

    def geturl(self):
        return "https://example.test/model"


class SetupTests(unittest.TestCase):
    def setUp(self):
        original = Path.cwd()
        tempdir = tempfile.TemporaryDirectory()
        os.chdir(tempdir.name)
        self.addCleanup(tempdir.cleanup)
        self.addCleanup(os.chdir, original)
        cm = contextlib.redirect_stderr(io.StringIO())
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        self.data = b"GGUF" + bytes(range(32))
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.binary = Path("path with spaces/llama-server")
        self.binary.parent.mkdir()
        self.binary.write_bytes(b"never executed")
        self.binary.chmod(0o755)
        self.weights = Path("custom.gguf")
        self.weights.write_bytes(self.data)
        self.final = Path("cached.gguf")
        self.part = Path("cached.gguf.part")
        self.manifest = Path(".local/host.json")

    def test_prebuilt_offline_no_probe(self):
        with (
            patch("subprocess.run", side_effect=AssertionError),
            patch("urllib.request.urlopen", side_effect=AssertionError),
        ):
            state = setup.prepare("desktop", str(self.binary), str(self.weights), skip_build=True)
            self.assertEqual(state["model_sha256"], self.digest)
            self.assertEqual(state["model"], str(self.weights.resolve()))
            self.assertEqual(state["server"], str(self.binary.resolve()))
            self.assertEqual(state["backend"], "CUDA")
            self.assertEqual(state, json.loads(self.manifest.read_text()))
            self.assertEqual(setup.prepare("desktop"), state)
            with self.assertRaisesRegex(RuntimeError, "role"):
                setup.prepare("cluster")
            self.binary.write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "digest"):
                setup.prepare("desktop")

    def test_hash_revalidation_for_overrides(self):
        state = setup.prepare("cluster", str(self.binary), str(self.weights))
        self.weights.write_bytes(self.data + b"different")
        with self.assertRaisesRegex(RuntimeError, "model changed"):
            setup.prepare("cluster")
        self.weights.write_bytes(b"not a gguf")
        with self.assertRaisesRegex(RuntimeError, "GGUF"):
            setup.prepare("cluster", model=str(self.weights))
        self.assertEqual(json.loads(self.manifest.read_text()), state)

    def test_prebuilt_pinned_model_custom_location(self):
        with (
            patch.object(setup, "MODEL_SHA", self.digest),
            patch("urllib.request.urlopen", side_effect=AssertionError),
        ):
            state = setup.prepare("desktop", str(self.binary), str(self.weights))
            self.assertEqual(state["model_revision"], setup.MODEL_REV)
            self.assertEqual(setup.prepare("desktop"), state)

    def test_resume_short_http_stream(self):
        responses = [
            Response(self.data[:5], **{"Content-Length": "36"}),
            Response(self.data[5:], 206, **{"Content-Range": "bytes 5-35/36"}),
        ]
        with (
            patch.object(setup, "MODEL_SHA", self.digest),
            patch("time.sleep"),
            patch("urllib.request.urlopen", side_effect=responses) as urlopen,
        ):
            self.assertEqual(setup.get_model(self.final), self.digest)
            self.assertEqual(urlopen.call_args.args[0].get_header("Range"), "bytes=5-")
            self.assertFalse(self.part.exists())
            self.assertEqual(self.final.read_bytes(), self.data)
            self.assertEqual(setup.get_model(self.final), self.digest)
            self.assertEqual(urlopen.call_count, 2)
            self.final.write_bytes(b"tainted")
            with self.assertRaisesRegex(RuntimeError, "Cached model"):
                setup.get_model(self.final)

    def test_server_ignores_range(self):
        self.part.write_bytes(self.data[:5])
        with (
            patch.object(setup, "MODEL_SHA", self.digest),
            patch("urllib.request.urlopen", return_value=Response(self.data)),
        ):
            self.assertEqual(setup.get_model(self.final), self.digest)
            self.assertEqual(self.final.read_bytes(), self.data)

    def test_corrupt_model_never_activated(self):
        with patch("urllib.request.urlopen", return_value=Response(b"wrong")):
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                setup.get_model(self.final)
            self.assertFalse(self.part.exists())
            self.assertFalse(self.final.exists())

    def test_backend_build_switches(self):
        cluster = setup._flags("cluster")
        desktop = setup._flags("desktop")
        self.assertIn("-DGGML_CUDA=OFF", cluster)
        self.assertIn("-DGGML_VULKAN=ON", cluster)
        self.assertIn("-DGGML_CUDA=ON", desktop)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", desktop)
        self.assertIn("-DGGML_VULKAN=OFF", desktop)
        for s in (cluster, desktop):
            self.assertIn("-DGGML_BACKEND_DL=OFF", s)
            self.assertIn("-DGGML_HIP=OFF", s)

    def test_pinned_source_identity_checked_before_build(self):
        commands = []

        def fake_run(cmd, **kwargs):
            commands.append(cmd)
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            if cmd[:2] == ["git", "clone"]:
                Path(cmd[-1]).mkdir()
            elif cmd[1] == "--build":
                binary = Path(cmd[2]) / "bin/llama-server"
                binary.parent.mkdir(parents=True)
                binary.write_bytes(b"build output")
                binary.chmod(0o755)

        def fake_version(cmd, env):
            if "rev-parse" in cmd:
                return setup.LLAMA_COMMIT
            if "status" in cmd:
                return ""
            return "example 1.2.3"

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch.object(setup, "_require"),
            patch.object(setup, "_version", return_value="bad"),
        ):
            with self.assertRaisesRegex(RuntimeError, "commit"):
                setup.prepare("desktop", model=str(self.weights))
        self.assertEqual(len(commands), 1)
        self.assertFalse(self.manifest.exists())

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch.object(setup, "_require"),
            patch.object(setup, "_version", side_effect=fake_version),
        ):
            meta = setup.prepare("desktop", model=str(self.weights), jobs=3)
            self.assertEqual(setup.prepare("desktop"), meta)
        self.assertEqual(len(commands), 4)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", commands[-2])
        self.assertEqual(commands[-1][-4:], ["--parallel", "3", "--target", "llama-server"])
        self.assertEqual(meta["llama_commit"], setup.LLAMA_COMMIT)

    def test_invalid_flags_or_missing_server(self):
        with self.assertRaises(ValueError):
            setup.prepare("unknown")
        with self.assertRaises(ValueError):
            setup.prepare("cluster", jobs=0)
        with patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "llama-server"):
                setup.prepare("cluster", skip_build=True)


if __name__ == "__main__":
    unittest.main()
