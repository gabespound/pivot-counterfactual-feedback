"""Detached PIVOT2 ROCm workers. No listener. The controller uses SSH stdin/stdout."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile
import zlib


ROOT = Path(__file__).resolve().parent
JOBS = ROOT / ".boost-jobs"
SLOT = r"(?:xtx[1-3]|vii[1-4])"
FIT = re.compile(r"0(?:09|[1-6][0-9]|7[0-8])")
PROBE = re.compile(rf"probe-{SLOT}-(?:05|15)(?:-legacy)?")
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f][.][0-7]")
MODELS = {"0.5B": "05", "1.5B": "15"}
SETUPS = {"setup": "scale.json", "legacy": "legacy.json"}
TORCH = {"main": "2.8.0+rocm6.4", "legacy": "2.6.0+rocm6.2.4"}
FILES = (
    "finished.json", "metrics.json", "input.json", "predictions.json",
    "adapter/adapter_model.safetensors", "adapter/adapter_config.json",
)
MAX_REQUEST = 64 << 20
MAX_DECODED = 512 << 20


def save(path, obj):
    data = obj if isinstance(obj, bytes) else (
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"),
                   ensure_ascii=False).encode() + b"\n"
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def private_dir(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o022:
        raise RuntimeError(f"Unsafe workspace {path}")
    return path


def key_ok(key):
    return key in SETUPS or FIT.fullmatch(key) or PROBE.fullmatch(key)


def probe_key(slot, size, runtime):
    if not re.fullmatch(SLOT, slot) or size not in MODELS or runtime not in ("main", "legacy"):
        raise ValueError("Unknown card, model or ROCm runtime")
    if runtime == "legacy" and not slot.startswith("vii"):
        raise ValueError("Legacy runtime is reserved for Radeon VII")
    return f"probe-{slot}-{MODELS[size]}" + ("-legacy" if runtime == "legacy" else "")


def unpack(payload):
    dec = zlib.decompressobj()
    raw = dec.decompress(payload, MAX_DECODED)
    if not dec.eof or dec.unused_data:
        raise ValueError("Truncated, excessive or concatenated fit request")
    return raw


def check_request(key, payload, args):
    if not key_ok(key) or len(payload) > MAX_REQUEST:
        raise ValueError("Unknown job or oversized payload")
    if key in SETUPS:
        if args or payload:
            raise ValueError("Setup takes no arguments or payload")
        return
    slot, size, runtime = args
    target = probe_key(slot, size, runtime)
    if PROBE.fullmatch(key):
        if key != target or payload:
            raise ValueError("Wrong probe identity or non-empty probe payload")
        return
    request = json.loads(unpack(payload))
    if (set(request) != {"info", "tasks"} or request["info"]["size"] != size
            or set(request["tasks"]) != {"prompts", "load", "train"}
            or request["tasks"]["load"] is not None):
        raise ValueError("Only fresh independent PIVOT2 fit requests are allowed")


def read(path):
    return json.loads(path.read_bytes())


def state_of(key):
    folder = JOBS / key
    path = folder / "state.json"
    if folder.is_symlink() or not path.is_file():
        return {}
    rec = read(path)
    if rec["state"] == "running":
        with (folder / "lock").open("a") as lk:
            try:
                fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                rec = read(path)
                if rec["state"] == "running":
                    rec["state"] = "interrupted"
    return rec


def status():
    out = {}
    for entry in sorted(JOBS.iterdir()):
        if not key_ok(entry.name):
            continue
        rec = state_of(entry.name)
        if not rec:
            continue
        rec["log"] = ""
        log = entry / "worker.log"
        if log.is_file() and (rec["state"] != "done" or not FIT.fullmatch(entry.name)):
            with log.open("rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - 3600))
                rec["log"] = f.read().decode(errors="replace").strip()[-1700:]
        out[entry.name] = rec
    return out


def environment():
    env = dict(os.environ)
    for key in list(env):
        if key in {"CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                   "GPU_DEVICE_ORDINAL", "PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE",
                   "VIRTUAL_ENV", "CONDA_PREFIX", "LD_PRELOAD", "CUDA_DEVICE_ORDER",
                   "AMD_VISIBLE_DEVICES", "HIP_DEVICE_ORDER", "LD_LIBRARY_PATH",
                   "ROCM_PATH", "HIP_PATH", "ROCBLAS_TENSILE_LIBPATH", "PYTORCH_ROCM_ARCH",
                   "TORCH_BLAS_PREFER_HIPBLASLT", "HIPBLASLT_TENSILE_LIBPATH"} or key.startswith("HSA_OVERRIDE"):
            del env[key]
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
               HF_HUB_DISABLE_TELEMETRY="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return env


# Ask the HIP runtime of the actual training wheel, not a different system installation.
# This unmasked process only enumerates BDFs. The model subprocess starts masked.
_ENUMERATE = r"""
import ctypes as c
import json
import re
from pathlib import Path
import torch
if not torch.version.hip:
    raise RuntimeError("The selected Python interpreter has no ROCm PyTorch")
maps = Path("/proc/self/maps").read_text().splitlines()
loaded = {fields[-1] for line in maps if len(fields := line.split(maxsplit=5)) == 6
          and re.fullmatch(r"libamdhip64[^/]*\.so(?:\.[0-9]+)*", Path(fields[-1]).name)}
if len(loaded) != 1:
    raise RuntimeError(f"Expected one loaded libamdhip64, found {loaded}")
hip = c.CDLL(next(iter(loaded)))
n = c.c_int()
code = hip.hipGetDeviceCount(c.byref(n))
if code or not (0 < n.value <= 256):
    raise RuntimeError(f"HIP enumeration returned {code}, count={n.value}. Check /dev/kfd and render access")
rows = []
for ordinal in range(n.value):
    buf = c.create_string_buffer(64)
    if hip.hipDeviceGetPCIBusId(buf, len(buf), ordinal):
        raise RuntimeError(f"Cannot read PCI address for HIP ordinal {ordinal}")
    rows.append(buf.value.decode("ascii").lower())
print(json.dumps(rows))
"""


def hip_ordinal(exe, bdf, env):
    raw = subprocess.check_output(
        [exe, "-I", "-B", "-c", _ENUMERATE], env=env, timeout=95, text=True
    )
    rows = json.loads(raw.splitlines()[-1])
    if not isinstance(rows, list) or rows.count(bdf) != 1:
        raise RuntimeError(f"Expected exactly one HIP device for {bdf}, saw {rows}")
    return rows.index(bdf)


def card(slot):
    from pivot import hardware
    devices = hardware.discover("cluster")
    found = [d for d in devices if d["id"] == slot]
    if len(found) != 1 or not BDF.fullmatch(found[0]["bdf"]):
        raise RuntimeError(f"Missing unique PCI address for {slot}")
    gpu = found[0]
    family = slot[:3]
    expected = {"xtx": "744c", "vii": "66af"}[family]
    if (gpu["device_id"] != expected or gpu["family"] != family
            or sum(d["bdf"] == gpu["bdf"] for d in devices) != 1):
        raise RuntimeError(f"Unexpected physical card for {slot}")
    return gpu


def busy(gpu):
    from pivot import hardware
    path = hardware._SYS_PCI / gpu["bdf"]
    used = int((path / "mem_info_vram_used").read_text().strip()) // (1 << 20)
    util = int((path / "gpu_busy_percent").read_text().strip())
    if used < 0 or not 0 <= util <= 100:
        raise RuntimeError(f"Invalid AMD counters at {gpu['bdf']}")
    if used > 2048 or util > 10:
        return f"{gpu['id']} {gpu['bdf']} in use ({used} MiB, {util}% busy)"
    return None


def acquire(stack, path, shared=False):
    f = stack.enter_context(path.open("rb" if shared else "a"))
    fcntl.flock(f, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    return f.fileno()


def lease(stack, gpu):
    # Per-user device locks also cover a second staging directory or study tag.
    home = Path.home() / ".local" / "share"
    lock_dir = private_dir(home / "pivot-fleet-device-locks")
    locks = [acquire(stack, lock_dir / (gpu["bdf"] + ".lock"))]
    # PIVOT2 measures with an exclusive lock. Refuse to interfere with this phase.
    for p in sorted(home.glob("pivot2-*/.local/device.lock")):
        if p.is_file() and not p.is_symlink():
            locks.append(acquire(stack, p, shared=True))
    return locks


def check_probe(result, state):
    if (result.get("ok") is not True or result.get("slot") != state["slot"]
            or result.get("bdf") != state["bdf"] or result.get("size") != state["model_size"]
            or result.get("torch") != TORCH[state["runtime"]]
            or result.get("helper_sha256") != digest((ROOT / "hipfit.py").read_bytes())):
        raise ValueError("Mismatched preflight report")


def launch(key, payload, args):
    check_request(key, payload, args)
    folder = private_dir(JOBS / key)
    fingerprint = digest(payload)
    with contextlib.ExitStack() as stack:
        gate = stack.enter_context((JOBS / "admission.lock").open("a"))
        fcntl.flock(gate, fcntl.LOCK_EX)
        saved, state_file = folder / "request.z", folder / "state.json"
        if saved.exists() and digest(saved.read_bytes()) != fingerprint:
            raise ValueError(f"Job {key} belongs to another request")
        try:
            fds = [acquire(stack, folder / "lock")]
        except BlockingIOError:
            return {"ok": True}
        old = read(state_file) if state_file.exists() else {}
        if old and old["input_sha"] != fingerprint:
            raise ValueError(f"Job {key} fingerprint changed")
        if old.get("state") == "done":
            return {"ok": True}
        state = dict(state="running", started=time.time(), input_sha=fingerprint,
                     attempt=old.get("attempt", 0) + 1, slot="", bdf="", runtime="")
        if key != "setup" and state_of("setup").get("state") != "done":
            return {"busy": "Awaiting AMD setup"}
        if key not in SETUPS:
            slot, size, runtime = args
            if runtime == "legacy" and state_of("legacy").get("state") != "done":
                return {"busy": "Awaiting legacy setup"}
            gpu = card(slot)
            state.update(slot=slot, bdf=gpu["bdf"], runtime=runtime, model_size=size)
            if FIT.fullmatch(key):
                probe = probe_key(*args)
                passed = state_of(probe)
                if (passed.get("state") != "done" or
                        any(passed.get(k) != state[k] for k in ("bdf", "slot", "model_size", "runtime"))):
                    return {"busy": f"Awaiting matching preflight {probe}"}
                state["probe_sha"] = passed["probe_sha"]
            try:
                fds.extend(lease(stack, gpu))
            except BlockingIOError:
                return {"busy": f"{slot} is reserved by another job or measurement"}
            active = busy(gpu)
            if active:
                return {"busy": active}
        if not saved.exists():
            save(saved, payload)
        save(state_file, state)
        with (folder / "worker.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, "-B", "-u", str(ROOT / "amdnode.py"), "_worker", key,
                 *map(str, fds)],
                cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                start_new_session=True, pass_fds=tuple(fds)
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
            raise IOError("Corrupt fit archive")
    dest = folder / "result.zip"
    os.replace(part, dest)
    return dict(size=dest.stat().st_size, sha=digest(dest.read_bytes()))


def worker(key, fds):
    folder = JOBS / key
    path = folder / "state.json"
    state = read(path)
    if state["state"] != "running" or not fds:
        raise RuntimeError("Unexpected worker invocation")
    # The parent has passed open and locked file descriptions. Do not unlock these
    # manually. OS close-on-exit releases them when the last child has exited.
    for fd in fds:
        os.fstat(fd)
    env = environment()

    def run(*cmd):
        subprocess.run(list(cmd), env=env, cwd=ROOT, check=True, pass_fds=tuple(fds))

    try:
        print(time.strftime("%FT%T"), "Starting", key, state["attempt"], state["slot"], state["bdf"])
        if key in SETUPS:
            run(sys.executable, "-B", "-u", "hipsetup.py", *(["--legacy"] if key == "legacy" else []))
            exe = read(ROOT / ".local" / SETUPS[key])["executable"]
            if not Path(exe).is_absolute() or not os.access(exe, os.X_OK):
                raise RuntimeError(f"Missing ROCm interpreter {exe}")
        else:
            slot, size, bdf = state["slot"], state["model_size"], state["bdf"]
            filename = SETUPS["setup" if state["runtime"] == "main" else "legacy"]
            exe = read(ROOT / ".local" / filename)["executable"]
            ordinal = hip_ordinal(exe, bdf, env)
            state["ordinal"] = ordinal
            save(path, state)
            print(f"Mapping {slot} {bdf} to HIP ordinal {ordinal} ({state['runtime']})")
            env["HIP_VISIBLE_DEVICES"] = str(ordinal)
            gpu = card(slot)
            if gpu["bdf"] != bdf:
                raise RuntimeError(f"PCI inventory changed for {slot}")
            # Re-check after interpreter startup. Foreign workloads may have arrived.
            for delay in (0, 1, 2):
                if delay:
                    time.sleep(delay)
                conflict = busy(gpu)
                if not conflict:
                    break
            if conflict:
                raise RuntimeError(conflict)
            opts = ["--slot", slot, "--bdf", bdf, "--size", size]
            if PROBE.fullmatch(key):
                with tempfile.TemporaryDirectory(dir=folder, prefix="probe-") as tmp:
                    report = Path(tmp) / "report.json"
                    run(exe, "-B", "-u", "hipfit.py", "--preflight", "--report", str(report), *opts)
                    result = read(report)
                    check_probe(result, state)
                    save(folder / "report.json", result)
                    state["probe_sha"] = digest((folder / "report.json").read_bytes())
            else:
                probe = probe_key(slot, size, state["runtime"])
                raw = (JOBS / probe / "report.json").read_bytes()
                if digest(raw) != state["probe_sha"]:
                    raise ValueError("Preflight report changed")
                result = json.loads(raw)
                check_probe(result, state)
                data = (folder / "request.z").read_bytes()
                if digest(data) != state["input_sha"]:
                    raise ValueError("Stored request changed")
                req = json.loads(unpack(data))
                with tempfile.TemporaryDirectory(dir=folder, prefix="attempt-") as tmp:
                    job = Path(tmp)
                    ready = job / "ready"
                    ready.mkdir()
                    save(ready / "input.json", req["info"])
                    save(job / "tasks.json", req["tasks"])
                    del req, data
                    run(exe, "-B", "-u", "hipfit.py", str(job), *opts)
                    meta = read(ready / "metrics.json")["pivot_fleet"]
                    if any(meta[k] != result[k] for k in (
                        "slot", "bdf", "arch", "torch", "hip", "arithmetic", "helper_sha256"
                    )):
                        raise ValueError("Fit identity differs from preflight")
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
    private_dir(JOBS)
    op, key, *args = sys.argv[1:]
    if op == "status" and key == "all" and not args:
        print(json.dumps(status()))
        return
    if not key_ok(key):
        raise ValueError("Unknown job key")
    if op == "start":
        print(json.dumps(launch(key, sys.stdin.buffer.read(MAX_REQUEST + 1), args)))
    elif op == "_worker":
        worker(key, list(map(int, args)))
    elif op == "chunk" and FIT.fullmatch(key):
        offset, n = map(int, args)
        state = state_of(key)
        if state.get("state") != "done" or not 0 <= offset < offset + n <= state["size"]:
            raise ValueError("Result missing or invalid range")
        with (JOBS / key / "result.zip").open("rb") as f:
            f.seek(offset)
            sys.stdout.buffer.write(f.read(n))
    else:
        raise ValueError("Unsupported operation")


if __name__ == "__main__":
    main()
