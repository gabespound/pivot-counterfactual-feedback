"""Prepare a benchmark GGUF and one llama-server per selected accelerator backend.

Run from the project root. Hardware verification takes place in the runner.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import hardware

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_TAG = "v1.1.0"
LLAMA_COMMIT = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_REV = "dd26da440ef0330c47919d1ecae0966d24022222"
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{MODEL_FILE}"
CHUNK = 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _log(msg: str) -> None:
    print("[setup] " + msg, file=sys.stderr, flush=True)


def _download_once(part: Path) -> None:
    """Append only when the server returned the exact range we requested."""
    pos = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "PIVOT/1.0", "Accept-Encoding": "identity"}
    if pos:
        headers["Range"] = f"bytes={pos}-"
    req = urllib.request.Request(MODEL_URL, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as res:
        if not res.geturl().startswith("https://"):
            raise RuntimeError("Model download redirected to a non-HTTPS address")
        if res.status == 206:
            span = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", res.headers.get("Content-Range", ""))
            if not span or int(span[1]) != pos or int(span[2]) < pos or int(span[2]) >= int(span[3]):
                raise RuntimeError(
                    "Invalid resumed download range. Check the HTTPS proxy or use --model."
                )
            total = int(span[3])
        elif res.status == 200:
            # Some servers ignore Range. Replacing the partial file is safe here.
            pos, total = 0, int(res.headers.get("Content-Length", 0))
        else:
            raise OSError(f"Unexpected download status {res.status}")
        _log(f"Downloading {MODEL_FILE} from byte {pos}")
        with part.open("ab" if pos else "wb") as f:
            while block := res.read(CHUNK):
                f.write(block)
                if f.tell() // CHUNK % 128 == 0:
                    _log(f"{f.tell() // CHUNK} MiB downloaded")
            f.flush()
            os.fsync(f.fileno())
            if total and f.tell() != total:
                raise OSError(f"Short model download ({f.tell()}/{total} bytes)")


def get_model(path: Path) -> str:
    """Verify the cache before reuse. Only our own temporary file may be reset."""
    if path.exists():
        if sha256(path) != MODEL_SHA:
            raise RuntimeError(f"Cached model changed: {path}. Move it aside and rerun setup.")
        return MODEL_SHA
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    if part.is_symlink():
        raise RuntimeError(f"Unexpected symlink at {part}")
    if part.exists() and sha256(part) == MODEL_SHA:
        part.replace(path)
        return MODEL_SHA
    for attempt in range(5):
        try:
            _download_once(part)
        except (OSError, http.client.HTTPException) as err:
            if isinstance(err, urllib.error.HTTPError) and err.code == 416:
                # Server rejected the offset of an already-checked bad partial.
                part.unlink(missing_ok=True)
            if attempt == 4:
                raise RuntimeError(
                    f"Could not download {MODEL_FILE}: {err}. "
                    "Rerun setup to resume or supply --model /path/to/model.gguf."
                ) from err
            _log(f"Download interrupted ({type(err).__name__}). Retrying.")
            time.sleep(2**attempt)
            continue
        if sha256(part) != MODEL_SHA:
            # Response completed but is not our model, e.g. an HTML block page.
            part.unlink()
            raise RuntimeError(
                "GGUF SHA-256 mismatch. Discarded partial file. "
                "Check connectivity or supply a compatible GGUF with --model."
            )
        part.replace(path)
        return MODEL_SHA
    raise AssertionError("unreachable")


def _version(command: list[str], env: dict[str, str]) -> str:
    output = subprocess.check_output(command, env=env, text=True, stderr=subprocess.STDOUT, timeout=30)
    return output.strip()


def _require(names: list[str], env: dict[str, str]) -> None:
    missing = [n for n in names if not shutil.which(n, path=env["PATH"])]
    if missing:
        raise RuntimeError(
            "Missing build commands: "
            + ", ".join(missing)
            + ". See README.md or pass --server /path/to/llama-server."
        )


def _flags(backend: str) -> list[str]:
    flags = [
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_BUILD_APP=OFF",
        "-DLLAMA_BUILD_TOOLS=ON",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_UI=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DLLAMA_OPENSSL=OFF",
        "-DGGML_BACKEND_DL=OFF",
        "-DGGML_HIP=OFF",
        "-DGGML_RPC=OFF",
        "-DGGML_CCACHE=OFF",
    ]
    if backend == "vulkan":
        flags.extend(("-DGGML_VULKAN=ON", "-DGGML_CUDA=OFF"))
    elif backend == "cuda":
        # Build subprocesses cannot see live cards. Let llama.cpp use portable
        # targets unless the user explicitly supplies CUDA architectures.
        flags.extend(("-DGGML_VULKAN=OFF", "-DGGML_CUDA=ON", "-DGGML_NATIVE=OFF"))
        arches = os.environ.get("PIVOT_CUDA_ARCHITECTURES")
        if arches:
            if arches not in {"all", "all-major"} and not all(
                re.fullmatch(r"[0-9]+[af]?(?:-real|-virtual)?", item)
                for item in arches.split(";")
            ):
                raise ValueError("PIVOT_CUDA_ARCHITECTURES must be a CMake architecture list")
            flags.append("-DCMAKE_CUDA_ARCHITECTURES=" + arches)
    else:
        raise ValueError(backend)
    return flags


def _build(base: Path, backend: str, jobs: int) -> tuple[Path, dict]:
    src = base / ("llama-" + LLAMA_TAG)
    flags = _flags(backend)
    # Distinct caches prevent a previous architecture selection from leaking into a build.
    key = hashlib.sha256(json.dumps(flags).encode()).hexdigest()[:12]
    out = base / f"build-{LLAMA_TAG}-{backend}-{key}"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        GIT_TERMINAL_PROMPT="0",
        CMAKE_BUILD_PARALLEL_LEVEL=str(jobs),
    )
    if backend == "cuda" and not shutil.which("nvcc", path=env["PATH"]):
        for root in ("/opt/cuda", "/usr/local/cuda"):
            if (Path(root) / "bin/nvcc").is_file():
                env["PATH"] = root + "/bin:" + env["PATH"]
                break
    _require(["git", "cmake", "c++", "make"] + (["nvcc"] if backend == "cuda" else []), env)
    versions = {c: _version([c, "--version"], env).splitlines()[0] for c in ("git", "cmake", "c++")}
    if backend == "cuda":
        versions["nvcc"] = _version(["nvcc", "--version"], env).splitlines()[-1]
    if not src.exists():
        _log(f"Cloning llama.cpp {LLAMA_TAG}")
        with tempfile.TemporaryDirectory(dir=base) as work:
            tmp = Path(work) / "source"
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    "--branch",
                    LLAMA_TAG,
                    "--single-branch",
                    LLAMA_REPO,
                    str(tmp),
                ],
                env=env,
                check=True,
            )
            if _version(["git", "-C", str(tmp), "rev-parse", "HEAD"], env) != LLAMA_COMMIT:
                raise RuntimeError("llama.cpp tag did not match pinned commit. Setup stopped.")
            tmp.rename(src)
    git = ["git", "-C", str(src)]
    if _version(git + ["rev-parse", "HEAD"], env) != LLAMA_COMMIT or _version(
        git + ["status", "--porcelain", "--untracked-files=normal"], env
    ):
        raise RuntimeError(
            f"Checkout at {src} does not match the clean pin. "
            "Move the checkout aside before restarting setup."
        )
    if backend == "vulkan":
        vk_cmake = (src / "ggml/src/ggml-vulkan/CMakeLists.txt").read_text()
        if "glslc" in vk_cmake.lower() and "ggml_vk_add_shaderc(" not in vk_cmake:
            _require(["glslc"], env)
        if shutil.which("glslc", path=env["PATH"]):
            versions["glslc"] = _version(["glslc", "--version"], env).splitlines()[0]
    _log(f"Building {backend} llama-server with {jobs} jobs")
    subprocess.run(
        ["cmake", "-S", str(src), "-B", str(out), "-G", "Unix Makefiles", *flags],
        env=env,
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run(
        ["cmake", "--build", str(out), "--parallel", str(jobs), "--target", "llama-server"],
        env=env,
        check=True,
        stdout=sys.stderr,
    )
    return out / "bin/llama-server", {
        "llama_commit": LLAMA_COMMIT,
        "llama_tag": LLAMA_TAG,
        "build_flags": flags,
        "tool_versions": versions,
    }


def _file(s: str | Path, executable: bool = False) -> Path:
    p = Path(s).expanduser().resolve()
    if not p.is_file() or not os.access(p, os.X_OK if executable else os.R_OK):
        raise RuntimeError(f"Expected {'an executable' if executable else 'a readable model'} at {p}")
    return p


def _server(base, backend, override, old, skip_build, jobs):
    """Use existing executables only when requested or previously verified here."""
    extra = {"llama_commit": None, "llama_tag": None, "build_flags": [], "tool_versions": {}}
    if override:
        binary = _file(override, True)
    elif old and (
        old["llama_commit"] is None
        or (old["llama_commit"] == LLAMA_COMMIT and old["build_flags"] == _flags(backend))
    ):
        binary = _file(old["server"], True)
        if sha256(binary) != old["server_sha256"]:
            raise RuntimeError(
                f"Cached {backend} server digest changed. Explicitly provide the replacement "
                f"with --server-{backend} or use a fresh project directory."
            )
        return old
    elif skip_build:
        candidate = shutil.which("llama-server")
        if not candidate:
            raise RuntimeError("No llama-server in PATH. Specify --server or omit --skip-build.")
        binary = _file(candidate, True)
    else:
        binary, extra = _build(base, backend, jobs)
        binary = _file(binary, True)
    return {"server": str(binary), "server_sha256": sha256(binary), **extra}


def verify_study_artifacts(host, role):
    """Check provenance in either a private host cache or a path-free run manifest."""
    if host.get("role") != role:
        raise RuntimeError("Benchmark host role mismatch")
    if not host.get("servers"):
        raise RuntimeError("Missing server metadata. Run setup in a fresh project directory.")
    if not re.fullmatch("[0-9a-f]{64}", host.get("model_sha256", "")):
        raise RuntimeError("Missing or invalid benchmark GGUF digest")
    if (host.get("model_repo"), host.get("model_revision")) != (
        (MODEL_REPO, MODEL_REV) if host["model_sha256"] == MODEL_SHA else (None, None)
    ):
        raise RuntimeError("Benchmark GGUF provenance mismatch")
    for backend, record in host["servers"].items():
        if backend not in ("cuda", "vulkan"):
            raise RuntimeError("Unsupported benchmark backend")
        if not re.fullmatch("[0-9a-f]{64}", record.get("server_sha256", "")):
            raise RuntimeError("Missing or invalid server digest")
        if record.get("llama_commit") is not None and (
            record["llama_commit"] != LLAMA_COMMIT or record.get("llama_tag") != LLAMA_TAG
        ):
            raise RuntimeError("Server build revision mismatch. Rerun setup.")


def prepare(
    role: str = "local",
    server: str | None = None,
    model: str | None = None,
    skip_build: bool = False,
    jobs: int = 4,
    *,
    server_cuda: str | None = None,
    server_vulkan: str | None = None,
) -> dict:
    """Build only selected backends. CLI overrides take priority over environment defaults."""
    if role not in {"local", "remote"} or jobs < 1:
        raise ValueError("Specify local or remote and a positive --jobs count")
    selected = sorted({gpu["backend"] for gpu in hardware.discover()})
    if not selected or not set(selected) <= {"cuda", "vulkan"}:
        raise RuntimeError("Select one or more supported GPUs before setup")
    overrides = {"cuda": server_cuda, "vulkan": server_vulkan}
    model = model or os.environ.get("PIVOT_MODEL")
    base = Path(".local").resolve()
    base.mkdir(exist_ok=True)
    dest = base / "host-v2.json"
    with (base / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(dest.read_text()) if dest.exists() else {}
        if old and old.get("role") != role:
            raise RuntimeError(
                "A different host role already uses this directory. "
                "Use separate project trees per host."
            )
        servers = {}
        for backend in selected:
            override = (
                overrides[backend]
                or server
                or os.environ.get("PIVOT_SERVER_" + backend.upper())
                or os.environ.get("PIVOT_SERVER")
            )
            servers[backend] = _server(
                base, backend, override, old.get("servers", {}).get(backend), skip_build, jobs
            )

        default_model = base / "models" / MODEL_FILE
        if model or (old and Path(old["model"]) != default_model):
            weights = _file(model or old["model"])
            with weights.open("rb") as f:
                if f.read(4) != b"GGUF":
                    raise RuntimeError(f"{weights} does not have a GGUF header")
            digest = sha256(weights)
            if weights == default_model and digest != MODEL_SHA:
                raise RuntimeError("The pinned cache location must contain the expected GGUF.")
            if not model and digest != old["model_sha256"]:
                raise RuntimeError("Cached model changed. Confirm the new path with --model.")
        else:
            weights = default_model
            digest = get_model(weights)
        data = {
            "role": role,
            "servers": servers,
            "model": str(weights),
            "model_sha256": digest,
            "model_revision": MODEL_REV if digest == MODEL_SHA else None,
            "model_repo": MODEL_REPO if digest == MODEL_SHA else None,
            "python": platform.python_version(),
            "kernel": platform.release(),
        }
        verify_study_artifacts(data, role)
        with tempfile.NamedTemporaryFile(dir=base, mode="w", delete=False) as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        Path(f.name).replace(dest)
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["local", "remote"], default="local")
    parser.add_argument("--server", help="Use an existing llama-server for all selected backends")
    parser.add_argument("--server-cuda", help="Use this executable for CUDA")
    parser.add_argument("--server-vulkan", help="Use this executable for Vulkan")
    parser.add_argument("--model", help="Use this local GGUF instead of downloading")
    parser.add_argument(
        "--skip-build", action="store_true", help="Require a previously prepared or PATH llama-server"
    )
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    try:
        result = prepare(**vars(parser.parse_args()))
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, ValueError) as exc:
        raise SystemExit(f"Host setup failed: {exc}\nSee README.md and rerun.") from exc
    _log(f"Ready: {', '.join(result['servers'])}, model SHA-256 {result['model_sha256']}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
