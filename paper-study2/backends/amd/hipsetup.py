"""Install the AMD study runtimes in private environments beside staged PIVOT2.

The primary runtime is PyTorch 2.8 / ROCm 6.4. An independently requested
legacy runtime uses PyTorch 2.6 / ROCm 6.2.4. Runtime identity is recorded
literally. Only a real per-card train/reload check can qualify a GPU.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

from pivot import policy_setup as setup
from pivot import scale
from pivot.common import lock, log, read, save

TORCH = {False: "2.8.0+rocm6.4", True: "2.6.0+rocm6.2.4"}
PYPI = "https://pypi.org/simple"
PIP_VERSION = "25.3"
PIP_HASH = "9655943313a94722b7774661c21049070f6bbb0a1516bf02f7c8d5d9201514cd"
_PROBE = """
import json, torch, peft, transformers
from transformers import Qwen2ForCausalLM
try:
    flags = torch._C._cuda_getArchFlags() or ""
except (AttributeError, RuntimeError):
    flags = ""
print(json.dumps(dict(hip=torch.version.hip, cuda=torch.version.cuda,
    torch=str(torch.__version__), peft=peft.__version__,
    transformers=transformers.__version__, flags=flags)))
"""


def pins(legacy):
    return {**setup.PINS, "torch": TORCH[legacy]}


def setup_env(base, tmp):
    env = setup._setup_env(tmp)
    # No GPU discovery or global caches during package installation.
    for k in list(env):
        if k.startswith(("HSA_OVERRIDE_GFX_VERSION", "PYTHONUSERBASE", "TORCH_DEVICE_BACKEND")):
            del env[k]
    env.update(
        PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME=str(base / "cache"),
        UV_CACHE_DIR=str(base / "uv-cache"), UV_PYTHON_INSTALL_DIR=str(base / "uv-python"),
        HF_HOME=str(base / "hf"), HF_HUB_DISABLE_TELEMETRY="1",
        HIP_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
    )
    return env


def make_venv(folder, env):
    # Ubuntu often has venv but no ensurepip. Bootstrap pip separately below.
    for exe in dict.fromkeys([sys.executable, shutil.which("python3.12"), shutil.which("python3.11")]):
        if exe and not subprocess.run(
            [exe, "-I", "-B", "-c",
             "import sys,venv;sys.exit(sys.version_info[:2] not in ((3,11),(3,12)))"],
            env=env, capture_output=True,
        ).returncode:
            setup._cmd([exe, "-I", "-B", "-m", "venv", "--without-pip", folder], env)
            return
    uv = shutil.which("uv") or Path.home() / ".local/bin/uv"
    if not Path(uv).is_file():
        raise RuntimeError("Need Python 3.11 or 3.12 with venv, or uv on the cluster")
    setup._cmd([uv, "--no-config", "venv", "--python", "3.12", "--allow-existing", folder], env)


def bootstrap_pip(py, env):
    """Install only the hash-pinned official pip wheel into the helper venv."""
    name = f"pip-{PIP_VERSION}-py3-none-any.whl"
    with urllib.request.urlopen(f"https://pypi.org/pypi/pip/{PIP_VERSION}/json", timeout=60) as r:
        links = json.load(r)["urls"]
    url = next(i["url"] for i in links if i["filename"] == name)
    if not url.startswith("https://files.pythonhosted.org/"):
        raise RuntimeError("Unexpected pip wheel origin")
    with urllib.request.urlopen(url, timeout=120) as r:
        raw = r.read(4 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != PIP_HASH:
        raise RuntimeError("pip bootstrap checksum failed")
    wheel = Path(env["TMPDIR"]) / name
    wheel.write_bytes(raw)
    setup._cmd([
        py, "-I", "-B", "-c",
        "import sys,runpy;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')",
        wheel, "--isolated", "--require-virtualenv", "--disable-pip-version-check",
        "install", "--no-index", "--ignore-installed", "--no-deps", wheel,
    ], env)


def packages(folder, env, legacy):
    """Resume partial installs without using another job's environment."""
    target = pins(legacy)
    marker = folder.with_name(folder.name + ".pivotfleet-v1")
    if any(p.is_symlink() for p in (folder, marker, folder / "bin", folder / "pyvenv.cfg")):
        raise RuntimeError("Unsafe ROCm environment path")
    if not marker.exists():
        if folder.exists():
            raise RuntimeError("Found unmanaged environment. Use a fresh helper directory.")
        marker.touch(mode=0o600, exist_ok=False)
    py = folder / "bin/python"
    if not (py.is_file() and (folder / "pyvenv.cfg").is_file()):
        make_venv(folder, env)
    # Original prefix and Python-version checks precede all package mutations.
    _, deps = setup._versions(folder, env)
    if deps.get("pip") != PIP_VERSION:
        bootstrap_pip(py, env)
    pip = [py, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
           "--require-virtualenv", "--no-input", "--cache-dir", str(folder.parent / "pip-cache")]
    install = pip + ["install", "--timeout", "180", "--retries", "6", "--resume-retries", "6",
                     "--only-binary=:all:", "--progress-bar", "off"]
    if deps.get("torch") != target["torch"]:
        index = "https://download.pytorch.org/whl/" + target["torch"].split("+")[1]
        log("[fleet] Installing", target["torch"], "from", index, "in", folder)
        setup._cmd(install + ["--index-url", index, "torch==" + target["torch"]], env)
    _, deps = setup._versions(folder, env)
    if any(deps.get(k) != v for k, v in target.items() if k != "torch"):
        # Keep PyPI dependency resolution from ever swapping in a CUDA build.
        constraints = Path(env["TMPDIR"]) / "constraints.txt"
        constraints.write_text("torch==" + target["torch"] + "\n", encoding="utf-8")
        specs = [f"{k}=={v}" for k, v in target.items() if k != "torch"]
        setup._cmd(install + ["--index-url", PYPI, "--constraint", constraints, *specs], env)
    version, deps = setup._versions(folder, env)
    bad = [k for k, v in target.items() if deps.get(k) != v]
    if bad:
        raise RuntimeError("ROCm environment pin mismatch: " + ", ".join(bad))
    setup._cmd(pip + ["check"], env)
    probe = json.loads(setup._cmd([py, "-I", "-B", "-c", _PROBE], env, capture=True).splitlines()[-1])
    validate(probe, legacy)
    arches = sorted(set(re.findall(r"gfx[0-9a-f]+", probe.get("flags", ""))))
    log("[fleet] Verified ROCm packages", py, "HIP", probe["hip"], "compiled targets", arches or "unknown")
    return dict(python=version, versions=deps, hip=probe["hip"], compiled_arches=arches)


def validate(probe, legacy):
    version = "6.2" if legacy else "6.4"
    hip = str(probe.get("hip") or "")
    if probe.get("cuda") is not None or not (hip == version or hip.startswith(version + ".")):
        raise RuntimeError(f"Expected ROCm {version}.x, found HIP={hip!r}, CUDA={probe.get('cuda')!r}")
    for key in ("torch", "transformers", "peft"):
        if probe.get(key) != pins(legacy)[key]:
            raise RuntimeError(f"Incorrect imported {key} version {probe.get(key)!r}")


def prepare(legacy=False):
    base = scale.ROOT / ".local"
    if base.is_symlink():
        raise RuntimeError("Unsafe staging directory")
    base.mkdir(mode=0o700, exist_ok=True)
    target = base / ("legacy.json" if legacy else "scale.json")
    folder = base / ("rocm624" if legacy else "rocm64")
    with lock(base / "hip-setup.lock"):
        if legacy and not (base / "scale.json").is_file():
            raise RuntimeError("Run primary setup first")
        with tempfile.TemporaryDirectory(prefix="install-", dir=base) as tmp:
            with ThreadPoolExecutor(max_workers=2) as pool:
                # Preserve pinned HTTPS URLs, ranged downloads, file hashes,
                # exact allowlist and optional PIVOT_POLICY_{LARGE_}DIR paths.
                models = {s: pool.submit(scale._model, base, base, s, not legacy)
                          for s in scale.POLICIES}
                identity = packages(folder, setup_env(base, tmp), legacy)
                paths = {size: str(f.result()) for size, f in models.items()}
        identity["policies"] = {s: scale.policy_id(s) for s in scale.POLICIES}
        if legacy:
            primary = read(base / "scale.json")
            if primary["paths"] != paths or primary["identity"]["policies"] != identity["policies"]:
                raise RuntimeError("Legacy runtime must use the verified primary checkpoints")
        manifest = dict(executable=str(folder / "bin/python"), paths=paths, identity=identity)
        save(target, manifest)
        log("[fleet] Verified environment and both policies", target)
        return manifest


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--legacy", action="store_true")
    args = cli.parse_args()
    if scale.ROOT != Path(__file__).resolve().parent:
        raise SystemExit("Place hipsetup.py beside the staged pivot package")
    prepare(args.legacy)
