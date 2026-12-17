"""Exercise bootstrap cache, pinned files, resume and GPU hiding without I/O to the web."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from pivot import policy_setup as p
from pivot.common import read


class FakeResponse(io.BytesIO):
    def __init__(self, payload, status, span):
        super().__init__(payload)
        self.status = status
        self.headers = {"Content-Range": span}

    def geturl(self):
        return "https://download.invalid/fake"


class TestPolicySetup(unittest.TestCase):
    def test_local_exact_only(self):
        data = b"policy fixture"
        h = sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as home:
            root = Path(home)
            src = root / "source"
            src.mkdir()
            (src / "model.safetensors").write_bytes(data)
            (src / "extra.py").write_text("never copied")
            with (
                patch.object(p, "ROOT", root),
                patch.dict(os.environ, PIVOT_POLICY_DIR=str(src)),
                patch.object(p, "_download", side_effect=AssertionError),
                patch.object(p, "FILES", {"model.safetensors": (len(data), h)}),
                patch.object(p, "_runtime", return_value=(sys.executable, dict(
                    python="3.11.2", versions=p.PINS))),
            ):
                m = p.prepare()
                self.assertEqual(read(root / ".local" / "policy.json"), m)
                self.assertEqual(m["model_sha256"], h)
                self.assertFalse((Path(m["model"]) / "extra.py").exists())
                del os.environ["PIVOT_POLICY_DIR"]
                self.assertEqual(p.prepare(), m)
                (Path(m["model"]) / "model.safetensors").write_bytes(data[::-1])
                with self.assertRaisesRegex(RuntimeError, "Invalid policy file"):
                    p.prepare()

    def test_separate_interpreter_is_not_modified(self):
        for backend in ("cuda", "rocm"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as home:
                path = Path(home) / "python"
                path.symlink_to(sys.executable)
                identity = dict(python="3.12", backend=backend, device="Example", dtype="torch.float32",
                                versions={"torch": "custom"}, runtime="example")
                gpu = dict(training_backend=backend)
                with (patch.dict(os.environ, PIVOT_POLICY_PYTHON=str(path)),
                      patch("pivot.hardware.trainer", return_value=gpu),
                      patch("pivot.hardware.gpu_env", return_value={}) as child,
                      patch.object(p, "_ensure_venv", side_effect=AssertionError),
                      patch.object(p, "_cmd", return_value=json.dumps(identity)) as cmd):
                    result = p._runtime(Path(home), install=True)
                    self.assertEqual(result, (str(path), identity))
                    child.assert_called_once_with(gpu, training=True, python=str(path))
                    self.assertEqual(cmd.call_count, 1)
                    self.assertEqual(cmd.call_args.args[0][:4], [path, "-B", "-I", "-c"])
                    self.assertNotIn("install", cmd.call_args.args[0])
                    self.assertNotIn("PYTHONPATH", cmd.call_args.args[1])

    def test_missing_runtime_is_a_clear_failure(self):
        with (tempfile.TemporaryDirectory() as home,
              patch.dict(os.environ, {}, clear=True),
              patch("pivot.hardware.trainer", return_value=dict(training_backend="rocm")),
              patch.object(p, "_cmd", side_effect=AssertionError)):
            with self.assertRaisesRegex(RuntimeError, "PIVOT_POLICY_PYTHON"):
                p._runtime(Path(home), install=True)
            os.environ["PIVOT_POLICY_PYTHON"] = str(Path(home) / "missing")
            with self.assertRaisesRegex(RuntimeError, "executable Python"):
                p._runtime(Path(home), install=True)

    def test_doctor_never_installs_or_downloads(self):
        with (tempfile.TemporaryDirectory() as home,
              patch.dict(os.environ, {}, clear=True),
              patch.object(p, "_create", side_effect=AssertionError),
              patch.object(p, "_download", side_effect=AssertionError)):
            base = Path(home)
            with self.assertRaisesRegex(RuntimeError, "Run setup"):
                p._ensure_venv(base, {}, install=False)
            with self.assertRaisesRegex(RuntimeError, "Run setup"):
                p._checkpoint(base, install=False)
            (base / "venv" / "bin").mkdir(parents=True)
            (base / "venv" / "bin" / "python").touch()
            (base / "venv" / "pyvenv.cfg").touch()
            with patch.object(p, "_versions", return_value=("3.11.2", {})), patch.object(
                p, "_cmd", side_effect=AssertionError
            ), self.assertRaisesRegex(RuntimeError, "Incompatible"):
                p._ensure_venv(base, {}, install=False)

    def test_download_resume_restart_and_malformed_range(self):
        with tempfile.TemporaryDirectory() as home:
            part = Path(home) / "file.part"
            part.write_bytes(b"abc")
            with patch.object(
                p.urllib.request, "urlopen", return_value=FakeResponse(b"de", 206, "bytes 3-4/5")
            ) as fetch:
                p._download("test", part, 5)
                self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=3-")
                self.assertEqual(part.read_bytes(), b"abcde")
            part.write_bytes(b"abc")
            with patch.object(
                p.urllib.request, "urlopen", return_value=FakeResponse(b"xyz12", 200, "")
            ):
                p._download("test", part, 5)
                self.assertEqual(part.read_bytes(), b"xyz12")
            part.write_bytes(b"abc")
            with patch.object(
                p.urllib.request, "urlopen", return_value=FakeResponse(b"cd", 206, "bytes 2-3/5")
            ):
                with self.assertRaisesRegex(RuntimeError, "resume range"):
                    p._download("test", part, 5)
                self.assertEqual(part.read_bytes(), b"abc")

    def test_cached_dependencies_skip_install(self):
        with tempfile.TemporaryDirectory() as home:
            root = Path(home)
            (root / "venv" / "bin").mkdir(parents=True)
            (root / "venv" / "bin" / "python").touch()
            (root / "venv" / "pyvenv.cfg").touch()
            with (
                patch.object(p, "_versions", return_value=("3.12.2", p.PINS)),
                patch.object(p, "_cmd") as cmd,
            ):
                p._ensure_venv(root, p._setup_env(root))
                self.assertFalse(any("install" in c.args[0] for c in cmd.call_args_list))
                self.assertTrue(
                    all(c.args[1]["CUDA_VISIBLE_DEVICES"] == "" for c in cmd.call_args_list)
                )

    def test_unsupported_interpreter_uses_managed_uv(self):
        with (
            patch.object(p.shutil, "which", side_effect=lambda s: "uv" if s == "uv" else None),
            patch.object(p.subprocess, "run") as run,
            patch.object(p, "_cmd") as cmd,
        ):
            run.return_value.returncode = 1
            p._create(Path("test-venv"), {})
            self.assertIn("--managed-python", cmd.call_args.args[0])

    def test_setup_env_hides_devices_and_package_targets(self):
        with patch.dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="0",
            HIP_VISIBLE_DEVICES="0",
            VIRTUAL_ENV="foreign",
            PIP_TARGET="foreign",
            PYTHONPATH="global",
        ):
            env = p._setup_env("/scratch/test")
            for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
                self.assertEqual(env[key], "")
            for key in ("PIP_TARGET", "VIRTUAL_ENV", "PYTHONPATH"):
                self.assertNotIn(key, env)


if __name__ == "__main__":
    unittest.main()
