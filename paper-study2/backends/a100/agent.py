"""Detached, project-local PIVOT2 A100 jobs. RPC stdin and stdout go over SSH."""

import csv
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / ".boost-jobs"
KEY = re.compile(r"setup|[0-9]{3}")
UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)
FILES = (
    "finished.json",
    "metrics.json",
    "input.json",
    "predictions.json",
    "adapter/adapter_model.safetensors",
    "adapter/adapter_config.json",
)
MIN_MIB = 23 * 1024
BATCH = 64


def save(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(
            obj
            if isinstance(obj, bytes)
            else json.dumps(
                obj, sort_keys=True, allow_nan=False, separators=(",", ":"), ensure_ascii=False
            ).encode()
            + b"\n"
        )
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def gpu(required=None):
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,memory.total,memory.free,mig.mode.current",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=20,
    )
    candidates = []
    for row in csv.reader(data.splitlines(), skipinitialspace=True):
        if len(row) != 5:
            continue
        uid, name, total, free, mig = (v.strip() for v in row)
        if required and uid != required:
            continue
        if (
            not UUID.fullmatch(uid)
            or not re.fullmatch(r"(?:NVIDIA\s+)?A100(?:[ -].*)?", name, re.I)
            or "MIG" in name.upper()
            or mig.lower().startswith("enabled")
        ):
            continue
        if int(total) >= 75 * 1024 and 0 <= int(free) <= int(total):
            candidates.append((int(free), uid))
    if not candidates:
        raise RuntimeError("Expected the same complete, non-MIG A100 80 GB via nvidia-smi")
    return max(candidates)


def record(folder):
    path = folder / "state.json"
    if not path.is_file():
        return {}
    info = json.loads(path.read_bytes())
    if info["state"] == "running":
        with (folder / "lock").open("a") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                info = json.loads(path.read_bytes())
                if info["state"] == "running":
                    info["state"] = "interrupted"
    return info


def status():
    results = {}
    for folder in sorted(JOBS.iterdir()):
        if not KEY.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        state = record(folder)
        if not state:
            continue
        log = folder / "worker.log"
        state["log"] = ""
        # Keep each poll small, even after dozens of training jobs have completed.
        if log.is_file() and (state["state"] != "done" or folder.name == "setup"):
            with log.open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 2400))
                state["log"] = stream.read().decode(errors="replace").strip()[-750:]
        results[folder.name] = state
    return results


def unpack(data):
    decoder = zlib.decompressobj()
    msg = decoder.decompress(data, 512 << 20)
    if not decoder.eof or decoder.unused_data:
        raise ValueError("Truncated, oversized or concatenated job request")
    return msg


def launch(key, payload):
    if key == "setup":
        if payload:
            raise ValueError("Setup takes no payload")
    else:
        unpack(payload)  # Never pin a truncated transfer to a job ID.
    fingerprint = digest(payload)
    folder = JOBS / key
    if folder.is_symlink():
        raise ValueError("Unsafe job path")
    folder.mkdir(mode=0o700, exist_ok=True)
    with (JOBS / "admission.lock").open("a") as gate, (folder / "lock").open("a") as lk:
        fcntl.flock(gate, fcntl.LOCK_EX)
        saved = folder / "request.z"
        if saved.exists() and digest(saved.read_bytes()) != fingerprint:
            raise ValueError(f"Another request already owns job {key}")
        try:
            fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"ok": True}
        state_file = folder / "state.json"
        if state_file.exists():
            old = json.loads(state_file.read_bytes())
            if old["input_sha"] != fingerprint:
                raise ValueError("Job fingerprint changed")
            if old["state"] == "done":
                return {"ok": True}
        records = status()
        setup = records.get("setup", {})
        if key != "setup" and setup.get("state") != "done":
            return {"busy": "Awaiting A100 environment and preflight"}
        free, uid = gpu(setup.get("uuid") if key != "setup" else None)
        # Newly launched CUDA processes may still be importing Python modules.
        outstanding = sum(
            1
            for other, state in records.items()
            if other != key and state["state"] == "running" and time.time() - state["started"] < 25
        )
        if free < MIN_MIB * (1 + outstanding):
            return {"busy": f"A100 has {free} MiB free, {outstanding} jobs still starting"}
        if not saved.exists():
            save(saved, payload)
        state = dict(state="running", started=time.time(), uuid=uid, input_sha=fingerprint)
        save(state_file, state)
        with (folder / "worker.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, "-u", str(ROOT / "agent.py"), "_worker", key, str(lk.fileno())],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
                pass_fds=(lk.fileno(),),
            )
    return {"ok": True}


def package(folder, ready):
    part = folder / "result.part"
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name in FILES:
            p = ready / name
            if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(ready):
                raise ValueError(f"Missing or unsafe fit file {name}")
            z.write(p, name)
    with zipfile.ZipFile(part) as z:
        if z.testzip():
            raise IOError("Incomplete result archive")
    dest = folder / "result.zip"
    os.replace(part, dest)
    return dict(size=dest.stat().st_size, sha=digest(dest.read_bytes()))


def worker(key, fd):
    folder = JOBS / key
    path = folder / "state.json"
    state = json.loads(path.read_bytes())
    with os.fdopen(fd, "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state["state"] != "running":
            raise RuntimeError("Worker was not scheduled")
        try:
            uid = state["uuid"]
            env = dict(os.environ)
            for k in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONOPTIMIZE"):
                env.pop(k, None)
            env.update(
                CUDA_VISIBLE_DEVICES=uid,
                PYTHONNOUSERSITE="1",
                PYTHONUNBUFFERED="1",
                PYTHONDONTWRITEBYTECODE="1",
                OMP_NUM_THREADS="4",
                OPENBLAS_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
                HF_HUB_DISABLE_TELEMETRY="1",
            )

            def run(cmd):
                # If this supervisor exits unexpectedly, the child keeps its lease until it exits.
                subprocess.run(cmd, cwd=ROOT, env=env, check=True, pass_fds=(fd,))

            print(time.strftime("%FT%T"), "Starting", key, "on", uid, flush=True)
            if key == "setup":
                run([sys.executable, "-u", "provision.py"])
            python = json.loads((ROOT / ".local/scale.json").read_bytes())["executable"]
            common = ["--uuid", uid, "--batch", str(BATCH)]
            if key == "setup":
                run([python, "-u", "gpu.py", "--preflight", *common])
            else:
                data = (folder / "request.z").read_bytes()
                if digest(data) != state["input_sha"]:
                    raise ValueError("Stored request changed")
                request = json.loads(unpack(data))
                if set(request) != {"info", "tasks"} or request["tasks"]["load"] is not None:
                    raise ValueError("Only fresh independent PIVOT2 fits are accepted")
                with tempfile.TemporaryDirectory(dir=folder, prefix="attempt-") as tmp:
                    job = Path(tmp)
                    ready = job / "ready"
                    ready.mkdir()
                    save(ready / "input.json", request["info"])
                    save(job / "tasks.json", request["tasks"])
                    del request, data
                    run([python, "-u", "gpu.py", str(job), *common])
                    state.update(package(folder, ready))
            state["state"] = "done"
            print(time.strftime("%FT%T"), "Completed", key)
        except BaseException:
            traceback.print_exc()
            state["state"] = "failed"
            raise SystemExit(1)
        finally:
            state["ended"] = time.time()
            save(path, state)


def main():
    os.umask(0o077)
    os.chdir(ROOT)
    if JOBS.is_symlink():
        raise RuntimeError("Unsafe staging root")
    JOBS.mkdir(mode=0o700, exist_ok=True)
    op, key, *args = sys.argv[1:]
    if op == "status" and key == "all":
        print(json.dumps(status()))
        return
    if not KEY.fullmatch(key):
        raise ValueError("Unknown job ID")
    if op == "start":
        print(json.dumps(launch(key, sys.stdin.buffer.read())))
    elif op == "_worker":
        worker(key, int(args[0]))
    elif op == "read" and key != "setup":
        off, count = map(int, args)
        folder = JOBS / key
        state = record(folder)
        if state.get("state") != "done" or not 0 <= off < off + count <= state["size"]:
            raise ValueError("Missing result or invalid byte range")
        with (folder / "result.zip").open("rb") as f:
            f.seek(off)
            sys.stdout.buffer.write(f.read(count))
    else:
        raise ValueError("Unsupported operation")


if __name__ == "__main__":
    main()
