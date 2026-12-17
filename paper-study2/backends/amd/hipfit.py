"""One isolated, PCI-checked PIVOT2 DPO fit or per-slot train/reload test on ROCm.

Invoke as a fresh process with exactly one HIP_VISIBLE_DEVICES ordinal.  The
ordinary PIVOT2 worker still checks the checkpoint digests, complete fit inputs,
action logits, adapter contents and package versions. All changes below are
process-local. Neither the coordinator's files nor its environment are edited.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import weakref
from pathlib import Path
from unittest.mock import patch

ADAPTER_SHA = "15c10246d7e8d2dba1d70e0d56f36418a0bde56469315a9efea45ef78a70942e"
SCALE_SHA = "036fc019c0e4d9c375bde7895d1cdb18a32085ff520d8306837ca96c249b9651"
TORCH = "2.8.0+rocm6.4"
LEGACY = "2.6.0+rocm6.2.4"
SLOT = re.compile(r"(?:xtx[1-3]|vii[1-4])")
BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")
PROCESS = {"xtx": "bf16-linear-sdpa-math", "vii": "bf16-fp32-linear-sdpa-math"}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_mask():
    require(re.fullmatch(r"[0-9]+", os.environ.get("HIP_VISIBLE_DEVICES", "")),
            "Expected one numeric HIP_VISIBLE_DEVICES ordinal")
    for key in os.environ:
        if key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL") or (
            key.startswith("HSA_OVERRIDE_GFX_VERSION")
        ):
            raise RuntimeError(f"Conflicting or overridden GPU identity via {key}")


def hip_bdf():
    """Use the same already-loaded HIP runtime as torch, including wheel SONAMEs."""
    libs = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and re.fullmatch(r"libamdhip64[^/]*\.so(?:\.[0-9]+)*",
                                             Path(fields[-1]).name):
            libs.add(fields[-1])
    require(len(libs) == 1, f"Expected a single loaded libamdhip64 runtime, got {libs}")
    lib = ctypes.CDLL(next(iter(libs)))
    count = ctypes.c_int()
    lib.hipGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.hipGetDeviceCount.restype = ctypes.c_int
    require(lib.hipGetDeviceCount(ctypes.byref(count)) == 0 and count.value == 1,
            "HIP must expose exactly one physical GPU")
    out = ctypes.create_string_buffer(64)
    query = lib.hipDeviceGetPCIBusId
    query.argtypes = [ctypes.POINTER(ctypes.c_char), ctypes.c_int, ctypes.c_int]
    query.restype = ctypes.c_int
    require(query(out, len(out), 0) == 0, "HIP PCI query failed")
    return out.value.decode("ascii").lower()


def verify_device(torch, slot, bdf):
    check_mask()
    require(SLOT.fullmatch(slot) and BDF.fullmatch(bdf), "Invalid AMD slot or PCI address")
    family = slot[:3]
    require(torch.version.hip and not torch.version.cuda, "A real PyTorch ROCm build is required")
    version = str(torch.__version__)
    require(version == TORCH or (family == "vii" and version == LEGACY),
            f"Unsupported torch build {version} on {slot}")
    c = torch.cuda  # PyTorch exposes HIP devices using this namespace.
    require(c.is_available() and c.device_count() == 1 and c.current_device() == 0,
            "Expected only one visible GPU in this child")
    actual = hip_bdf()
    require(actual == bdf, f"HIP selected {actual}, expected {slot} at {bdf}")
    props = c.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    expected, minimum = ("gfx1100", 21) if family == "xtx" else ("gfx906", 14)
    require(arch == expected and props.total_memory >= minimum * 2**30,
            f"Unexpected architecture or VRAM on {slot} at {bdf}: {arch}, {props.total_memory}")
    return dict(slot=slot, bdf=bdf, arch=arch, gpu=c.get_device_name(0),
                torch=version, hip=str(torch.version.hip), arithmetic=PROCESS[family],
                adapter_source_sha256=ADAPTER_SHA, helper_sha256=sha(__file__),
                training_and_reference_batches_unchanged=True,
                original_evaluation_batches=True, deterministic_algorithms_requested=True)


@contextlib.contextmanager
def portable_linear(torch):
    """Use FP32 GEMMs on gfx906, rounding layer outputs back to BF16.

    Preserve the stored BF16 base and leave trainable FP32 LoRA layers on their
    native path. Cache only exact FP32 expansions of frozen matrix weights to
    avoid re-reading every base parameter on each forward and recomputation.
    """
    original = torch.nn.Linear.forward
    cache = weakref.WeakKeyDictionary()
    stats = {"expanded_matrices": 0, "portable_calls": 0}

    def linear(module, input):
        w = module.weight
        if w.dtype != torch.bfloat16 or input.dtype != torch.bfloat16:
            return original(module, input)
        stats["portable_calls"] += 1
        bias = module.bias
        if w.requires_grad or torch.is_inference(w):
            matrix = w.float()
        else:
            signature = (id(w), w._version, w.device, w.shape)
            previous = cache.get(module)
            if previous is None or previous[0] != signature:
                previous = (signature, w.float())
                cache[module] = previous
                stats["expanded_matrices"] += 1
            matrix = previous[1]
        out = torch.nn.functional.linear(input.float(), matrix,
                                         None if bias is None else bias.float())
        return out.to(torch.bfloat16)

    with patch.object(torch.nn.Linear, "forward", linear):
        yield stats


@contextlib.contextmanager
def math_sdpa(torch):
    """Use PyTorch's explicit math SDPA and FP32 internal accumulation."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backend = torch.backends.cuda
    switch = getattr(backend, "allow_fp16_bf16_reduction_math_sdp", None)
    old = backend.fp16_bf16_reduction_math_sdp_allowed() if switch else None
    if switch:
        switch(False)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        if switch:
            switch(old)


@contextlib.contextmanager
def override(scale, torch, meta):
    """Use the original fit implementation with a real HIP guard and package pin."""
    adapter = scale.adapter
    require(sha(adapter.__file__) == ADAPTER_SHA and sha(scale.__file__) == SCALE_SHA,
            "Unexpected PIVOT2 adapter or worker revision")
    original = adapter._run

    def check(runtime):
        require(verify_device(runtime, meta["slot"], meta["bdf"]) == meta,
                "Selected GPU changed")

    def display(*args, **kwargs):
        if args and isinstance(args[0], str):
            args = (args[0].replace("[RTX 3080]", "[" + meta["slot"] + "]"), *args[1:])
        print(*args, **kwargs)

    def run(*args, **kwargs):
        start = time.monotonic()
        portable = meta["arch"] == "gfx906"
        with math_sdpa(torch), (
            portable_linear(torch) if portable else contextlib.nullcontext({})
        ) as stats:
            out = original(*args, **kwargs)
        if portable:
            require(stats["portable_calls"] > 0, "No BF16 base layers reached portable GEMM")
        require(torch.are_deterministic_algorithms_enabled(), "Lost deterministic execution")
        metrics = out["metrics"]
        require(metrics["dtype"] == "torch.bfloat16" and metrics["device"] == meta["gpu"],
                "Unexpected fit device or precision")
        metrics["pivot_fleet"] = dict(meta, **stats, elapsed_seconds=time.monotonic() - start)
        return out

    with (
        patch.object(adapter, "_check_uuid", check_mask),
        patch.object(adapter, "_check_gpu", check),
        patch.object(adapter, "_run", run),
        patch.object(adapter, "print", display, create=True),
        patch.object(scale.setup, "PINS", {**scale.setup.PINS, "torch": meta["torch"]}),
    ):
        yield


def preflight(scale, size, meta):
    """Real optimizer step, fresh model reload, tensor check and A-F comparison."""
    opts = dict(epochs=1, batch_size=2, accum=1, eval_batch_size=16, max_length=1536)
    prompts = {str(i): f"Trial {i}. " + "value " * (500 + i) + "\nA or B?"
               for i in range(16)}
    train = [dict(prompt=v, choices=scale.ACTIONS, chosen="A", rejected="B")
             for v in list(prompts.values())[:2]]
    with tempfile.TemporaryDirectory(prefix="hip-test-", dir=scale.ROOT / ".local") as tmp:
        def trial(name, samples, parent=None):
            job = Path(tmp) / name
            dst = job / "ready"
            sha256 = scale.filehash(parent / "finished.json") if parent else None
            info = scale._inputs(size, "smoke", 89, samples, prompts, opts, parent=sha256)
            scale.save(dst / "input.json", info)
            scale.save(job / "tasks.json", dict(train=samples, prompts=prompts,
                                                load=str(parent) if parent else None))
            scale._worker(job)
            return dst, scale._load(dst, info, prompts, need_weights=True)

        dst, first = trial("fit", train)
        _, second = trial("reload", [], dst)
        m = scale.read(dst / "metrics.json")
        require(m["optimizer_steps"] == 1 and m["trainable_params"] > 0 and
                len(m["epoch_losses"]) == 1 and math.isfinite(m["epoch_losses"][0]),
                f"{size} smoke fit did not complete a finite optimizer step")
        require(m["pivot_fleet"]["bdf"] == meta["bdf"], "Smoke test used wrong GPU")
        return dict(meta, ok=True, size=size, reload_max_error=scale._verify_reload(first, second),
                    peak_bytes=m["peak_allocated_bytes"], pivot_fleet=m["pivot_fleet"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", nargs="?", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--report", type=Path)
    p.add_argument("--slot", required=True)
    p.add_argument("--bdf", type=str.lower, required=True)
    p.add_argument("--size", choices=("0.5B", "1.5B"), required=True)
    a = p.parse_args()
    if bool(a.job) == a.preflight or bool(a.report) != a.preflight:
        p.error("Use JOBDIR or --preflight --report PATH")
    check_mask()
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      ROCBLAS_DEFAULT_ATOMICS_MODE="0", HIPBLAS_WORKSPACE_CONFIG=":4096:8")
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    from pivot import scale
    require(scale.ROOT == root == Path.cwd().resolve(), "Must run from staged AMD root")
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    meta = verify_device(torch, a.slot, a.bdf)
    print("[HIP] Device checked", json.dumps(meta, sort_keys=True), flush=True)
    with override(scale, torch, meta):
        if a.preflight:
            report = preflight(scale, a.size, meta)
            scale.save(a.report, report)
            print("[HIP] Train and reload passed", json.dumps(report, sort_keys=True), flush=True)
        else:
            job = a.job.resolve(strict=True)
            here = job / "ready"
            require(not (here / "finished.json").exists(), "Refusing completed fit destination")
            info = scale.read(here / "input.json")
            require(info["size"] == a.size and info["parent"] is None and info["n_train"] > 0
                    and info["config"]["mode"] == "dpo"
                    and scale.read(job / "tasks.json")["load"] is None,
                    "Expected a fresh DPO fit for the preflighted policy size")
            scale._worker(job)
            metrics = scale.read(here / "metrics.json")
            print("[HIP] Fit complete", metrics["device"], metrics["pivot_fleet"], flush=True)


if __name__ == "__main__":
    main()
