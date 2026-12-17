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
        vars_only = {k: v for k, v in os.environ.items() if not k.startswith("PIVOT_")}
        env = patch.dict(os.environ, vars_only, clear=True)
        env.start()
        self.addCleanup(env.stop)
        cards = patch.object(setup.hardware, "discover", return_value=[{"backend": "cuda"}])
        self.discover = cards.start()
        self.addCleanup(cards.stop)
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
        self.manifest = Path(".local/host-v2.json")

    def test_prebuilt_offline_without_download_or_build(self):
        with (
            patch("subprocess.run", side_effect=AssertionError),
            patch("urllib.request.urlopen", side_effect=AssertionError),
        ):
            state = setup.prepare("local", str(self.binary), str(self.weights), skip_build=True)
            self.assertEqual(state["model_sha256"], self.digest)
            self.assertEqual(state["model"], str(self.weights.resolve()))
            self.assertEqual(state["servers"]["cuda"]["server"], str(self.binary.resolve()))
            self.assertIsNone(state["servers"]["cuda"]["llama_commit"])
            self.assertEqual(state, json.loads(self.manifest.read_text()))
            self.assertEqual(setup.prepare("local"), state)
            with self.assertRaisesRegex(RuntimeError, "role"):
                setup.prepare("remote")
            self.binary.write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeError, "digest"):
                setup.prepare("local")

    def test_hash_revalidation_for_overrides(self):
        state = setup.prepare("remote", str(self.binary), str(self.weights))
        self.weights.write_bytes(self.data + b"different")
        with self.assertRaisesRegex(RuntimeError, "model changed"):
            setup.prepare("remote")
        self.weights.write_bytes(b"not a gguf")
        with self.assertRaisesRegex(RuntimeError, "GGUF"):
            setup.prepare("remote", model=str(self.weights))
        self.assertEqual(json.loads(self.manifest.read_text()), state)

    def test_prebuilt_pinned_model_custom_location(self):
        with (
            patch.object(setup, "MODEL_SHA", self.digest),
            patch("urllib.request.urlopen", side_effect=AssertionError),
        ):
            state = setup.prepare("local", str(self.binary), str(self.weights))
            self.assertEqual(state["model_revision"], setup.MODEL_REV)
            self.assertEqual(setup.prepare("local"), state)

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
        vk = setup._flags("vulkan")
        cuda = setup._flags("cuda")
        self.assertIn("-DGGML_CUDA=OFF", vk)
        self.assertIn("-DGGML_VULKAN=ON", vk)
        self.assertIn("-DGGML_CUDA=ON", cuda)
        self.assertIn("-DGGML_NATIVE=OFF", cuda)
        self.assertFalse(any("CUDA_ARCHITECTURES" in x for x in cuda))
        self.assertIn("-DGGML_VULKAN=OFF", cuda)
        for flags in (vk, cuda):
            self.assertIn("-DGGML_BACKEND_DL=OFF", flags)
            self.assertIn("-DGGML_HIP=OFF", flags)
        os.environ["PIVOT_CUDA_ARCHITECTURES"] = "all-major"
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=all-major", setup._flags("cuda"))
        self.assertEqual(vk, setup._flags("vulkan"))
        os.environ["PIVOT_CUDA_ARCHITECTURES"] = "invalid"
        with self.assertRaises(ValueError):
            setup._flags("cuda")
        with self.assertRaises(ValueError):
            setup._flags("unknown")

    def test_backend_specific_servers_and_env_paths(self):
        self.discover.return_value = [
            {"backend": "cuda"}, {"backend": "vulkan"}, {"backend": "cuda"}
        ]
        second = self.binary.with_name("other server")
        second.write_bytes(b"second executable")
        second.chmod(0o755)
        os.environ.update(
            PIVOT_SERVER=str(self.binary),
            PIVOT_SERVER_VULKAN=str(second),
            PIVOT_MODEL=str(self.weights),
        )
        with patch.object(setup, "_build", side_effect=AssertionError):
            host = setup.prepare()
        self.assertEqual(set(host["servers"]), {"cuda", "vulkan"})
        self.assertEqual(host["servers"]["vulkan"]["server"], str(second.resolve()))
        self.assertEqual(host["servers"]["cuda"]["server"], str(self.binary.resolve()))
        self.assertEqual(host["model"], str(self.weights.resolve()))
        setup.verify_study_artifacts(host, "local")
        self.assertEqual(host, json.loads(self.manifest.read_text()))
        del os.environ["PIVOT_SERVER_VULKAN"], os.environ["PIVOT_SERVER"]
        second.write_bytes(b"changed binary")
        with self.assertRaisesRegex(RuntimeError, "vulkan server digest"):
            setup.prepare()
        self.assertEqual(host, json.loads(self.manifest.read_text()))

    def test_distinct_backends_built_once(self):
        self.discover.return_value = [
            {"backend": "vulkan"}, {"backend": "vulkan"}, {"backend": "cuda"}
        ]
        def build(base, backend, jobs):
            return self.binary, {
                "llama_commit": setup.LLAMA_COMMIT,
                "llama_tag": setup.LLAMA_TAG,
                "build_flags": setup._flags(backend),
                "tool_versions": {},
            }
        with patch.object(setup, "_build", side_effect=build) as build_once:
            first = setup.prepare("remote", model=str(self.weights))
            self.assertEqual(setup.prepare("remote"), first)
            self.assertEqual([call.args[1] for call in build_once.call_args_list], ["cuda", "vulkan"])
            os.environ["PIVOT_CUDA_ARCHITECTURES"] = "all"
            setup.prepare("remote")
            self.assertEqual(build_once.call_count, 3)
            self.assertEqual(build_once.call_args.args[1], "cuda")

    def test_no_hardware_or_unknown_backend(self):
        for devices in ([], [{"backend": "unknown"}]):
            self.discover.return_value = devices
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                setup.prepare()
            self.assertFalse(self.manifest.exists())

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
                setup.prepare("local", model=str(self.weights))
        self.assertEqual(len(commands), 1)
        self.assertFalse(self.manifest.exists())

        with (
            patch("subprocess.run", side_effect=fake_run),
            patch.object(setup, "_require"),
            patch.object(setup, "_version", side_effect=fake_version),
        ):
            meta = setup.prepare("local", model=str(self.weights), jobs=3)
            self.assertEqual(setup.prepare("local"), meta)
        self.assertEqual(len(commands), 4)
        self.assertIn("-DGGML_CUDA=ON", commands[-2])
        self.assertEqual(commands[-1][-4:], ["--parallel", "3", "--target", "llama-server"])
        self.assertEqual(meta["servers"]["cuda"]["llama_commit"], setup.LLAMA_COMMIT)

    def test_invalid_flags_or_missing_server(self):
        with self.assertRaises(ValueError):
            setup.prepare("unknown")
        with self.assertRaises(ValueError):
            setup.prepare("remote", jobs=0)
        with patch("shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "llama-server"):
                setup.prepare("remote", skip_build=True)


if __name__ == "__main__":
    unittest.main()
