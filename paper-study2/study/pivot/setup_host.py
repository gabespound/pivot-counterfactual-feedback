"""Prepare a pinned local llama-server and GGUF without probing GPUs or using sudo.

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

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_TAG = "v1.1.0"
LLAMA_COMMIT = "171527522610996f5f0acf12334e185156ca8f44"
MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
MODEL_REV = "dd26da440ef0330c47919d1ecae0966d24022222"
MODEL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
MODEL_SHA = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{MODEL_FILE}"
CHUNK = 1024 * 1024

# The two executables that produced the first study. Never import executable
# code simply because a neighbouring project claims it built a pinned tag.
V1_SERVER_SHA = {
    "cluster": "1f3e6c388d0999be66bb4c7ac9809b22047f9d0590d30b46bf61a0ecd16027f5",
    "desktop": "89a3920c96096fb1465b373ee49f6773dd0457cd465150f3dd4848d3b096bdc0",
}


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
            if (
                not span
                or int(span[1]) != pos
                or int(span[2]) < pos
                or int(span[2]) >= int(span[3])
            ):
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
                "Check connectivity and the pinned file in docs/FLEET.md."
            )
        part.replace(path)
        return MODEL_SHA
    raise AssertionError("unreachable")


def _version(command: list[str], env: dict[str, str]) -> str:
    output = subprocess.check_output(
        command, env=env, text=True, stderr=subprocess.STDOUT, timeout=30
    )
    return output.strip()


def _require(names: list[str], env: dict[str, str]) -> None:
    missing = [n for n in names if not shutil.which(n, path=env["PATH"])]
    if missing:
        raise RuntimeError(
            "Missing build commands: "
            + ", ".join(missing)
            + ". See docs/FLEET.md or pass --server /path/to/llama-server."
        )


def _flags(role: str) -> list[str]:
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
    if role == "cluster":
        flags.extend(("-DGGML_VULKAN=ON", "-DGGML_CUDA=OFF"))
    elif role == "desktop":
        flags.extend(("-DGGML_VULKAN=OFF", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=86"))
    else:
        raise ValueError(role)
    return flags


def _build(base: Path, role: str, jobs: int) -> tuple[Path, dict]:
    src = base / ("llama-" + LLAMA_TAG)
    out = base / ("build-" + LLAMA_TAG + "-" + role)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        GIT_TERMINAL_PROMPT="0",
        CMAKE_BUILD_PARALLEL_LEVEL=str(jobs),
    )
    if role == "desktop" and not shutil.which("nvcc", path=env["PATH"]):
        for root in ("/opt/cuda", "/usr/local/cuda"):
            if (Path(root) / "bin/nvcc").is_file():
                env["PATH"] = root + "/bin:" + env["PATH"]
                break
    _require(["git", "cmake", "c++", "make"] + (["nvcc"] if role == "desktop" else []), env)
    versions = {c: _version([c, "--version"], env).splitlines()[0] for c in ("git", "cmake", "c++")}
    if role == "desktop":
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
    if role == "cluster":
        vk_cmake = (src / "ggml/src/ggml-vulkan/CMakeLists.txt").read_text()
        if "glslc" in vk_cmake.lower() and "ggml_vk_add_shaderc(" not in vk_cmake:
            _require(["glslc"], env)
        if shutil.which("glslc", path=env["PATH"]):
            versions["glslc"] = _version(["glslc", "--version"], env).splitlines()[0]
    flags = _flags(role)
    _log(f"Building {role} llama-server with {jobs} jobs")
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
        raise RuntimeError(
            f"Expected {'an executable' if executable else 'a readable model'} at {p}"
        )
    return p


def _copy_verified(src: Path, dest: Path, expected: str, binary: bool = False) -> bool:
    """Import only pinned bytes, never share or rewrite another run's files."""
    if dest.exists() or dest.is_symlink():
        if dest.is_symlink() or not dest.is_file() or sha256(dest) != expected:
            raise RuntimeError(f"Unexpected cached file {dest}. Move it aside before retrying.")
        return True
    if not src.is_file() or src.is_symlink():
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "artifact"
        shutil.copyfile(src, tmp)
        if sha256(tmp) != expected:
            _log(f"Earlier {src.name} did not match the study digest. Skipping import.")
            return False
        tmp.chmod(0o700 if binary else 0o600)
        tmp.replace(dest)
    _log(f"Verified and copied {src.name} from PIVOT.")
    return True


def _import_previous(previous, base, role, server, model):
    """Copy server and GGUF independently. A missing artifact uses normal setup."""
    previous = Path(previous).expanduser().resolve() / ".local"
    weights = base / "models" / MODEL_FILE
    if not model:
        _copy_verified(previous / "models" / MODEL_FILE, weights, MODEL_SHA)
    binary = base / "imported" / "llama-server"
    src = previous / f"build-{LLAMA_TAG}-{role}" / "bin" / "llama-server"
    if server or not _copy_verified(src, binary, V1_SERVER_SHA[role], binary=True):
        return {}
    # These metadata describe the two specific binaries above. No paths or
    # unverified version strings are taken from the old project.
    return dict(
        role=role,
        server=str(binary),
        server_sha256=V1_SERVER_SHA[role],
        model=str(weights),
        llama_tag=LLAMA_TAG,
        llama_commit=LLAMA_COMMIT,
        build_flags=_flags(role),
        tool_versions={"provenance": "matched first study binary by SHA-256"},
    )


def verify_study_artifacts(host, role):
    """Preflight gate, before invoking any server in the measurement pipeline."""
    backend = "CUDA" if role == "desktop" else "Vulkan"
    if host["role"] != role or host["backend"] != backend:
        raise RuntimeError("Benchmark host role/backend mismatch")
    if (host["model_sha256"], host["model_repo"], host["model_revision"]) != (
        MODEL_SHA,
        MODEL_REPO,
        MODEL_REV,
    ):
        raise RuntimeError("PIVOT2 requires the pinned benchmark GGUF")
    pinned_build = (
        host.get("llama_commit") == LLAMA_COMMIT
        and host.get("llama_tag") == LLAMA_TAG
        and host.get("build_flags") == _flags(role)
    )
    if not pinned_build and host["server_sha256"] != V1_SERVER_SHA[role]:
        raise RuntimeError("PIVOT2 requires the pinned build or exact original server")


def prepare(
    role: str,
    server: str | None = None,
    model: str | None = None,
    skip_build: bool = False,
    jobs: int = 4,
    previous: str | Path | None = None,
) -> dict:
    """Install or verify this host's artifacts. Explicit paths supersede cached overrides."""
    if role not in {"cluster", "desktop"} or jobs < 1:
        raise ValueError("Specify cluster or desktop and a positive --jobs count")
    base = Path(".local").resolve()
    base.mkdir(exist_ok=True)
    dest = base / "host.json"
    with (base / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(dest.read_text()) if dest.exists() else {}
        if not old and previous:
            old = _import_previous(previous, base, role, server, model)
        if old and old.get("role") != role:
            raise RuntimeError(
                "A different host role already uses this directory. "
                "Use separate project trees per host."
            )
        extra = {"llama_commit": None, "llama_tag": None, "build_flags": [], "tool_versions": {}}
        if server:
            binary = _file(server, True)
        elif old and (old["llama_commit"] is None or old["llama_commit"] == LLAMA_COMMIT):
            binary = _file(old["server"], True)
            if sha256(binary) != old["server_sha256"]:
                raise RuntimeError(
                    "Cached server digest changed. Pass --server explicitly "
                    "to accept a replacement, or rebuild in a fresh directory."
                )
            extra.update({key: old[key] for key in extra})
        elif skip_build:
            candidate = shutil.which("llama-server")
            if not candidate:
                raise RuntimeError(
                    "No llama-server in PATH. Specify --server or omit --skip-build."
                )
            binary = _file(candidate, True)
        else:
            binary, extra = _build(base, role, jobs)
            binary = _file(binary, True)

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
            "backend": "Vulkan" if role == "cluster" else "CUDA",
            "server": str(binary),
            "server_sha256": sha256(binary),
            "model": str(weights),
            "model_sha256": digest,
            "model_revision": MODEL_REV if digest == MODEL_SHA else None,
            "model_repo": MODEL_REPO if digest == MODEL_SHA else None,
            "python": platform.python_version(),
            "kernel": platform.release(),
            **extra,
        }
        with tempfile.NamedTemporaryFile(dir=base, mode="w", delete=False) as f:
            json.dump(data, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        Path(f.name).replace(dest)
        return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=["cluster", "desktop"], required=True)
    parser.add_argument("--server", help="Use this local llama-server instead of compiling")
    parser.add_argument("--model", help="Use this local GGUF instead of downloading")
    parser.add_argument("--previous", help="Read-only cache source from the original experiment")
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Require a previously prepared or PATH llama-server",
    )
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    try:
        result = prepare(**vars(parser.parse_args()))
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, ValueError) as exc:
        raise SystemExit(f"Host setup failed: {exc}\nSee docs/FLEET.md and rerun.") from exc
    _log(f"Ready: {result['role']} / {result['backend']}, model SHA-256 {result['model_sha256']}")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
