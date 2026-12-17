"""Run from a fresh tree, extract the report kit and replay it with no GPU or network."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from pivot.bundle import verify
from pivot.common import ROOT


class BundleTests(unittest.TestCase):
    def test_clean_export_replay(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "release"
            root.mkdir()
            for pattern in [
                "run.py",
                "run.sh",
                "README.md",
                "LICENSE",
                "docs/*.md",
                "tools/*.py",
                "configs/*.json",
                "pivot/*.py",
                "tests/*.py",
            ]:
                for path in ROOT.glob(pattern):
                    down = root / path.relative_to(ROOT)
                    down.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, down)
            for key in [".local/private.key", "runs/demo/_host/remote/log"]:
                secret = root / key
                secret.parent.mkdir(parents=True, exist_ok=True)
                secret.write_text("exclude me")

            def run(folder, *args, ok=True):
                result = subprocess.run(
                    [sys.executable, "run.py", *args],
                    cwd=folder,
                    text=True,
                    capture_output=True,
                    timeout=120,
                )
                self.assertEqual(result.returncode == 0, ok, result.stderr)
                return result.stderr + result.stdout

            run(root, "demo")
            self.assertIn("Simulated scores", run(root, "status", "demo"))
            z = root / "return/PIVOT2-demo-results.zip"
            self.assertGreater(verify(z), 20)
            extracted = Path(t) / "archive"
            with ZipFile(z) as archive:
                self.assertFalse(
                    any("_host/" in s or s.startswith(".local/") for s in archive.namelist())
                )
                archive.extractall(extracted)
            run(extracted, "replay", "demo")
            report = extracted / "runs/demo/report.html"
            self.assertIn("SIMULATED DATA", report.read_text())
            report.write_text("changed")
            self.assertIn("Recomputation mismatch", run(extracted, "replay", "demo", ok=False))
            with ZipFile(z, "a") as archive:
                archive.writestr("extra", "unlisted")
            with self.assertRaises(ValueError):
                verify(z)
