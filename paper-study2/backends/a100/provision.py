"""Run on the A100 inside the staged project. Build a private, resumable scale.json."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pivot import policy_setup as setup
from pivot import scale
from pivot.common import lock, log, save


def _uv(base, env):
    """Use an existing uv, or install a private copy with pip when available."""
    for candidate in (
        shutil.which("uv"),
        Path.home() / ".local/bin/uv",
        base / "uv-bootstrap/bin/uv",
    ):
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    if shutil.which("python3.12") or shutil.which("python3.11"):
        # pip is optional on some Ubuntu images. The original setup can use ensurepip.
        log("[boost] Checking for a private uv installation before native venv setup")
    try:
        setup._cmd(
            [
                sys.executable,
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "install",
                "--no-cache-dir",
                "--upgrade",
                "--target",
                base / "uv-bootstrap",
                "uv==0.13.15",
            ],
            env,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    tool = base / "uv-bootstrap/bin/uv"
    return str(tool) if tool.is_file() and os.access(tool, os.X_OK) else None


def _install(base, env):
    """Only mutate the A100 helper's own environment, even on a partial retry."""
    venv = base / "venv"
    mark = base / "boost-environment-v1"
    if venv.is_symlink() or mark.is_symlink():
        raise RuntimeError("Refusing a symlinked managed environment")
    if not mark.exists():
        if venv.exists():
            raise RuntimeError("Found an incompatible existing venv. Use a fresh helper directory.")
        mark.touch(mode=0o600, exist_ok=False)
    env.update(
        UV_CACHE_DIR=str(base / "uv-cache"),
        UV_HTTP_TIMEOUT="180",
        UV_HTTP_RETRIES="6",
        UV_LINK_MODE="hardlink",
        UV_NO_PROGRESS="1",
        XDG_CACHE_HOME=str(base / "cache"),
    )
    tool = _uv(base, env)
    if tool:
        try:
            if not (venv / "bin/python").is_file() or not (venv / "pyvenv.cfg").is_file():
                # uv can obtain Python if neither supported version is installed locally.
                py = next((p for p in ("python3.12", "python3.11") if shutil.which(p)), "3.12")
                setup._cmd(
                    [tool, "--no-config", "venv", "--allow-existing", "--python", py, "--seed", venv],
                    env,
                )
            python = venv / "bin/python"
            if subprocess.run(
                [python, "-I", "-m", "pip", "--version"], env=env, capture_output=True
            ).returncode:
                setup._cmd([tool, "--no-config", "pip", "install", "--python", python, "pip"], env)
            specs = [f"{k}=={v}" for k, v in setup.PINS.items()]
            setup._cmd(
                [
                    tool,
                    "--no-config",
                    "pip",
                    "install",
                    "--python",
                    python,
                    "--torch-backend",
                    "cu128",
                    *specs,
                ],
                env,
            )
            check = scale._existing(env, venv)
            if check:
                return venv, check
        except (OSError, subprocess.CalledProcessError):
            log("[boost] uv setup failed, trying the original PIVOT CUDA installer")
    return venv, setup._ensure_venv(base, env)


def _environment(base, previous):
    with tempfile.TemporaryDirectory(prefix="install-", dir=base) as scratch:
        env = setup._setup_env(scratch)
        env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_TELEMETRY="1")
        explicit = os.getenv("PIVOT_A100_VENV")
        candidates = [base / "venv", previous / "venv"]
        if explicit:
            candidates.insert(0, Path(explicit).expanduser().resolve(strict=True))
        for venv in candidates:
            found = scale._existing(env, venv)
            if found:
                log("[boost] Verified compatible environment", venv)
                return venv, found
            if explicit:
                raise RuntimeError("PIVOT_A100_VENV does not meet the pinned PIVOT environment")
        log("[boost] Installing the pinned PIVOT packages on the A100 host")
        return _install(base, env)


def prepare():
    base = scale.ROOT / ".local"
    if base.is_symlink():
        raise RuntimeError("Refusing symlinked staging directory")
    base.mkdir(mode=0o700, exist_ok=True)
    previous = (
        Path(os.getenv("PIVOT_PREVIOUS") or scale.ROOT.parent / "PIVOT").expanduser().resolve()
        / ".local"
    )
    with lock(base / "policy-setup.lock"):
        # Keep the original pinned URL, ranged resume, byte count, digest and file-set checks.
        with ThreadPoolExecutor(max_workers=2) as pool:
            downloads = {
                size: pool.submit(scale._model, base, previous, size, True) for size in scale.POLICIES
            }
            venv, (python, versions) = _environment(base, previous)
            paths = {size: str(f.result()) for size, f in downloads.items()}
        if not python.startswith(("3.11.", "3.12.")) or any(
            versions.get(name) != version for name, version in setup.PINS.items()
        ):
            raise RuntimeError("A100 training interpreter or pinned dependency mismatch")
        identity = dict(
            policies={size: scale.policy_id(size) for size in scale.POLICIES},
            python=python,
            versions=versions,
        )
        manifest = dict(executable=str(venv / "bin/python"), paths=paths, identity=identity)
        save(base / "scale.json", manifest)
        log("[boost] A100 environment and both policy snapshots verified", manifest["executable"])
        return manifest


if __name__ == "__main__":
    os.umask(0o077)
    if scale.ROOT != Path(__file__).resolve().parent:
        raise SystemExit("Place provision.py beside the staged pivot package")
    prepare()
