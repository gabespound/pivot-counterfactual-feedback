"""Repeatable setup of the policy checkpoint and training venv."""

from __future__ import annotations

import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from .common import ROOT, filehash, lock, log, save

REPO = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
FILES = {
    "config.json": (659, "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"),
    "tokenizer_config.json": (7305, "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"),
    "tokenizer.json": (7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
    "model.safetensors": (
        988097824,
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    ),
}
PINS = {
    "torch": "2.8.0+cu128",
    "transformers": "4.57.3",
    "tokenizers": "0.22.1",
    "peft": "0.18.0",
    "accelerate": "1.12.0",
    "huggingface-hub": "0.36.0",
    "safetensors": "0.6.2",
    "numpy": "2.2.6",
}
_PROBE = """
import importlib.metadata as md, sys, json, re, platform
def norm(s):
    return re.sub(r"[-_.]+", "-", s).lower()
print(json.dumps(dict(prefix=sys.prefix, python=platform.python_version(),
      versions={norm(d.metadata["Name"]):d.version for d in md.distributions()})))
"""


def _setup_env(tmp):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX"}
        and not k.startswith(("PIP_", "UV_"))
    }
    env.update(
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        NVIDIA_VISIBLE_DEVICES="void",
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TMPDIR=str(tmp),
    )
    return env


def _cmd(args, env, *, capture=False):
    result = subprocess.run(
        [str(x) for x in args],
        env=env,
        check=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE if capture else sys.stderr,
        stderr=sys.stderr,
        text=True,
    )
    return result.stdout


def _create(venv, env):
    candidates = [sys.executable, shutil.which("python3.11"), shutil.which("python3.12")]
    test = "import sys,venv,ensurepip; sys.exit(sys.version_info[:2] not in ((3,11),(3,12)))"
    for executable in dict.fromkeys(candidates):
        if (
            executable
            and subprocess.run([executable, "-I", "-c", test], env=env, capture_output=True).returncode
            == 0
        ):
            _cmd([executable, "-I", "-m", "venv", venv], env)
            return
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv or Python 3.11/3.12 with venv and ensurepip. See docs/SCALE.md")
    _cmd([uv, "venv", "--no-project", "--managed-python", "--python", "3.11", "--seed", venv], env)


def _versions(venv, env):
    py = venv / "bin" / "python"
    result = json.loads(_cmd([py, "-B", "-I", "-c", _PROBE], env, capture=True))
    if Path(result["prefix"]).resolve() != venv.resolve() or not result["python"].startswith(
        ("3.11.", "3.12.")
    ):
        raise RuntimeError("Incompatible .local/venv. Move it aside before running setup again.")
    return result["python"], result["versions"]


def _ensure_venv(base, env, *, install=True):
    venv = base / "venv"
    if not venv.exists():
        if not install:
            raise RuntimeError("Missing managed training environment. Run setup first.")
        log("[policy] Preparing isolated Python environment")
        _create(venv, env)
    py = venv / "bin" / "python"
    if not (venv / "pyvenv.cfg").is_file() or not py.is_file() or venv.is_symlink():
        raise RuntimeError("Invalid .local/venv. Move it aside before running setup again.")
    version, deps = _versions(venv, env)
    if not install and any(deps.get(k) != v for k, v in PINS.items()):
        raise RuntimeError("Incompatible managed training environment. Run setup first.")
    pip = [
        py,
        "-I",
        "-m",
        "pip",
        "--isolated",
        "--disable-pip-version-check",
        "--require-virtualenv",
        "--no-input",
    ]
    pip_install = pip + ["install", "--timeout", "120", "--retries", "4"]
    if deps.get("torch") != PINS["torch"]:
        log("[policy] Installing the CUDA 12.8 PyTorch wheel and its runtime dependencies")
        _cmd(
            pip_install
            + ["--index-url", "https://download.pytorch.org/whl/cu128", "torch==" + PINS["torch"]],
            env,
        )
    remaining = [f"{k}=={v}" for k, v in PINS.items() if k != "torch"]
    if any(deps.get(k) != v for k, v in PINS.items() if k != "torch"):
        log("[policy] Installing pinned training packages")
        _cmd(pip_install + ["--index-url", "https://pypi.org/simple"] + remaining, env)
    version, deps = _versions(venv, env)
    if any(deps.get(k) != v for k, v in PINS.items()):
        raise RuntimeError("Training venv has incorrect package versions. See docs/SCALE.md")
    _cmd(pip + ["check"], env)
    return version, deps


def _runtime_probe():
    """Run inside the selected interpreter with the same device mask as a fit."""
    import importlib.metadata as md
    import platform

    if sys.version_info < (3, 10):
        raise RuntimeError("Policy training requires Python 3.10+")
    from .adapter import _check_gpu, _gpu_dtype
    import torch

    _check_gpu(torch)
    dtype = _gpu_dtype(torch)
    # Test the selected runtime and dtype before downloading any model.
    x = torch.ones((8, 8), dtype=dtype, device="cuda:0")
    if (x @ x)[0, 0].item() != 8:
        raise RuntimeError("Invalid GPU matrix product during policy setup")
    import peft
    import transformers
    from transformers import Qwen2ForCausalLM

    versions = {k: md.version(k) for k in PINS}
    versions.update(torch=str(torch.__version__), transformers=transformers.__version__,
                    peft=peft.__version__)
    print(json.dumps(dict(
        python=platform.python_version(),
        versions=versions,
        backend=os.environ["PIVOT_TRAIN_BACKEND"],
        runtime=str(getattr(torch.version, "hip", None) or torch.version.cuda),
        device=torch.cuda.get_device_name(0),
        dtype=str(dtype),
    )))


def _runtime(base, install, previous=None, *, gpu=None):
    """Use an explicit, untouched interpreter or the managed CUDA environment."""
    from . import hardware

    if gpu is None:
        gpu = hardware.trainer()
    selected = os.getenv("PIVOT_POLICY_PYTHON")
    if selected is not None:
        path = shutil.which(os.path.expanduser(selected))
        if not path:
            raise RuntimeError("PIVOT_POLICY_PYTHON must point to an executable Python interpreter")
        # Resolving an interpreter symlink may bypass its virtual environment.
        py = Path(path).absolute()
    else:
        if gpu["training_backend"] != "cuda":
            raise RuntimeError("Set PIVOT_POLICY_PYTHON to a compatible ROCm PyTorch environment")
        with tempfile.TemporaryDirectory(prefix="pip-", dir=base) as tmp:
            env = _setup_env(tmp)
            cache = base
            if (previous is not None and not (base / "venv").exists()
                    and (previous / "venv" / "pyvenv.cfg").is_file()):
                try:
                    _ensure_venv(previous, env, install=False)
                except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError):
                    log("[policy] Previous environment incompatible. Checking local installation.")
                else:
                    cache = previous
            if cache == base:
                _ensure_venv(base, env, install=install)
        py = cache / "venv" / "bin" / "python"

    return str(py), _probe_device(py, gpu)


def _probe_device(py, gpu):
    from . import hardware

    env = hardware.gpu_env(gpu, training=True, python=str(py))
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    command = ("import sys; sys.path.insert(0, sys.argv[1]); "
               "from pivot.policy_setup import _runtime_probe; _runtime_probe()")
    try:
        raw = _cmd([py, "-B", "-I", "-c", command, ROOT], env, capture=True)
        identity = json.loads(raw.strip().splitlines()[-1])
    except (subprocess.CalledProcessError, IndexError, ValueError) as exc:
        raise RuntimeError(
            "Policy runtime check failed. Check the selected GPU, PyTorch build and "
            "model packages. Set PIVOT_POLICY_PYTHON to the intended environment's interpreter. "
            "If your driver cannot execute BF16 operations, try PIVOT_TRAIN_DTYPE=fp32."
        ) from exc
    if identity["backend"] != gpu["training_backend"]:
        raise RuntimeError("Runtime check selected a different GPU backend")
    log("[policy]", identity["backend"], identity["device"], identity["dtype"])
    return identity


def _verify(path, size, sha):
    if not path.is_file() or path.stat().st_size != size or filehash(path) != sha:
        raise RuntimeError(
            f"Invalid policy file {path.name}. Verify the pinned revision. "
            "Move any stale cached file aside and retry. See docs/SCALE.md"
        )


def _download(name, part, size, *, repo=REPO, revision=REVISION):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    for attempt in range(4):
        offset = part.stat().st_size if part.exists() else 0
        if offset == size:
            return
        headers = {"User-Agent": "PIVOT/1.0", "Accept-Encoding": "identity"}
        if 0 < offset < size:
            headers["Range"] = f"bytes={offset}-"
        else:
            offset = 0
        log(f"[policy] Fetching {name} from byte {offset:,} of {size:,}")
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as r:
                if r.status == 200:
                    offset = 0
                elif r.status == 206:
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                    if (not m or int(m[1]) != offset or int(m[3]) != size
                            or not offset <= int(m[2]) < size):
                        raise RuntimeError("Invalid policy file resume range")
                else:
                    raise RuntimeError("Unexpected policy file response")
                if not r.geturl().startswith("https://"):
                    raise RuntimeError("Refusing non-HTTPS policy download")
                report_at = offset + 256 * 1024**2
                with part.open("ab" if offset else "wb") as output:
                    while chunk := r.read(4 * 1024 * 1024):
                        if output.tell() + len(chunk) > size:
                            raise RuntimeError("Policy download larger than pinned file")
                        output.write(chunk)
                        if output.tell() >= report_at:
                            log(f"[policy] {repo} {name} {output.tell() / 1024**2:.0f} MiB")
                            report_at = output.tell() + 256 * 1024**2
            if part.stat().st_size == size:
                return
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError):
            # Signed transfer URLs can contain credentials. Do not log redirects.
            pass
        if attempt < 3:
            time.sleep(2**attempt)
    raise RuntimeError(
        f"Could not download {name}. Retry or supply PIVOT_POLICY_DIR. See docs/SCALE.md"
    )


def _checkpoint(base, *, install=True):
    target = base / "qwen-policy"
    target.mkdir(exist_ok=True)
    src = os.environ.get("PIVOT_POLICY_DIR")
    source = Path(src).expanduser().resolve(strict=True) if src else None
    allowed = set(FILES) | {name + ".part" for name in FILES}
    if target.is_symlink() or any(p.is_symlink() or p.name not in allowed for p in target.iterdir()):
        raise RuntimeError("Unexpected files under .local/qwen-policy. Move it aside and retry.")
    for name, (size, sha) in FILES.items():
        dst = target / name
        if source is not None:
            _verify(source / name, size, sha)
        if dst.exists():
            _verify(dst, size, sha)
            continue
        if not install:
            raise RuntimeError(f"Missing {dst}. Run setup first.")
        part = target / (name + ".part")
        if source is not None:
            shutil.copyfile(source / name, part)
        else:
            _download(name, part, size)
        _verify(part, size, sha)
        part.replace(dst)
    return target


def prepare(install=True):
    """Verify the selected policy runtime and model, installing only during setup."""
    base = ROOT / ".local"
    base.mkdir(exist_ok=True)
    with lock(base / "policy-setup.lock"):
        executable, runtime = _runtime(base, install)
        model = _checkpoint(base, install=install)
        info = dict(
            model=str(model),
            executable=executable,
            model_sha256=FILES["model.safetensors"][1],
            revision=REVISION,
            repo=REPO,
            hashes={name: pair[1] for name, pair in FILES.items()},
            **runtime,
        )
        save(base / "policy.json", info)
        log("[policy] Local training environment and configuration verified")
        return info


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Policy setup failed: {error}. See docs/SCALE.md") from None
