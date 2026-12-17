"""Run one original PIVOT2 policy fit in an isolated process on an A100 80 GB.

The only adjusted compute path is the final, frozen evaluation. The frozen
training references, batch order, optimizer and adapter reload checks are intact.
Invoke from the staged PIVOT2 root with the exact policy Python environment.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ADAPTER_SHA = "15c10246d7e8d2dba1d70e0d56f36418a0bde56469315a9efea45ef78a70942e"
UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)


def a100(torch, uuid):
    if not UUID.fullmatch(uuid) or os.getenv("CUDA_VISIBLE_DEVICES") != uuid:
        raise RuntimeError("Expected exactly the selected physical A100 UUID")
    c = torch.cuda
    if not torch.version.cuda or not c.is_available() or c.device_count() != 1:
        raise RuntimeError("Expected one visible CUDA device")
    name = c.get_device_name(0).strip()
    props = c.get_device_properties(0)
    if (
        not re.fullmatch(r"(?:NVIDIA\s+)?A100(?:[ -].*)?", name, re.IGNORECASE)
        or "MIG" in name.upper()
        or props.total_memory < 75 * 2**30
        or c.get_device_capability(0) != (8, 0)
        or not c.is_bf16_supported()
    ):
        raise RuntimeError(f"Expected a full BF16-capable A100 80 GB, found {name}")
    actual = getattr(props, "uuid", None)
    if actual is not None and str(actual).lower().removeprefix("gpu-") != uuid[4:].lower():
        raise RuntimeError("CUDA UUID and requested GPU do not match")


def _print(*args, **kw):
    if args and isinstance(args[0], str):
        args = (args[0].replace("[RTX 3080]", "[A100]"), *args[1:])
    print(*args, **kw)


def _score(torch, batch, logits):
    values = logits(batch).cpu()
    if not torch.isfinite(values).all().item():
        raise FloatingPointError("Non-finite policy logits")
    return values.tolist()


def _compare(rows, old):
    """Apply PIVOT2's reload tolerances and check the six-way argmax as well."""
    worst, flips, violations = 0.0, 0, 0
    for a, b in zip(rows, old, strict=True):
        if len(a) < 6 or len(b) < 6:
            raise ValueError("Expected at least six action logits")
        flips += int(max(range(6), key=a.__getitem__) != max(range(6), key=b.__getitem__))
        for x, y in zip(a[:6], b[:6]):
            delta = abs(x - y)
            worst = max(worst, delta)
            violations += int(delta > max(0.015625, min(0.125, max(abs(x), abs(y)) / 128)))
    return worst, flips, violations


def evaluate(torch, inputs, ordered, logits, base, requested, stats):
    """Score, checking complete original-size chunks at three length quantiles.

    Drop just the evaluation cache on an OOM. Fallback never repeats training.
    """
    count = len(ordered)
    if not base or not count:
        raise ValueError("Missing evaluation data or batch size")
    limit = max(base, requested)
    starts = sorted({0, (count // 2 // base) * base, ((count - 1) // base) * base})
    stats.update(
        original_effective_batch=base, requested_batch=requested, unique_prompts=count, attempts=[]
    )
    while True:
        rec = dict(batch=limit)
        stats["attempts"].append(rec)
        cache = {}
        try:
            audited = set()
            if limit > base and count > base:
                # Evaluate the same full, length-ordered batches as the main loop.
                # Check early, avoiding a wasted full pass if the new shape drifts.
                audited = {
                    i // limit * limit for lo in starts for i in range(lo, min(count, lo + base))
                }
                for lo in sorted(audited):
                    batch = ordered[lo : lo + limit]
                    cache.update(zip(batch, _score(torch, batch, logits), strict=True))
                worst, flips, violations, checked = 0.0, 0, 0, 0
                for lo in starts:
                    batch = ordered[lo : lo + base]
                    delta, n, bad = _compare([cache[k] for k in batch], _score(torch, batch, logits))
                    worst = max(worst, delta)
                    flips += n
                    violations += bad
                    checked += len(batch)
                rec.update(
                    max_abs_drift=worst,
                    sampled=checked,
                    argmax_changes=flips,
                    out_of_tolerance=violations,
                )
                print("[A100] Batch audit", rec, flush=True)
                if flips or violations:
                    rec["retry"] = "batch_drift"
                    print("[A100] Rescoring all evaluation prompts at original batch", flush=True)
                    limit = base
                    continue
            for lo in range(0, count, limit):
                if lo % 1024 < limit:
                    print(f"[A100] Evaluating {lo} / {count} prompts, batch {limit}", flush=True)
                if lo not in audited:
                    batch = ordered[lo : lo + limit]
                    cache.update(zip(batch, _score(torch, batch, logits), strict=True))
            stats.update(effective_eval_batch=min(count, limit), batch_limit=limit)
            return [cache[p] for p in inputs]
        except torch.cuda.OutOfMemoryError:
            if limit <= base:
                raise
            rec["retry"] = "oom"
        # Do this outside the exception handler so failed forward tensors are freed.
        cache.clear()
        torch.cuda.empty_cache()
        limit = max(base, limit // 2)
        print("[A100] Evaluation OOM, retrying at", limit, flush=True)


@contextlib.contextmanager
def override(adapter, uuid, batch):
    """Use a checked copy of the pinned function without touching any project source."""
    if hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest() != ADAPTER_SHA:
        raise RuntimeError("Unrecognized PIVOT2 adapter revision")
    src = inspect.getsource(adapter._run)
    needle = "        next_log = 0\n"
    if src.count(needle) != 1 or "in infer(eval_prompts)" not in src:
        raise RuntimeError("Unexpected PIVOT evaluation path")
    # Do not change infer(train_prompts), which supplies DPO reference margins.
    src = src.replace(
        needle,
        """        if inputs is eval_prompts:
            return _evaluate(torch, inputs, by_length, logits, limit, _batch_limit, _stats)
"""
        + needle,
    )
    stats = {}

    def check(torch):
        a100(torch, uuid)

    ns = dict(
        vars(adapter),
        _evaluate=evaluate,
        _batch_limit=batch,
        _stats=stats,
        _check_gpu=check,
        print=_print,
    )
    exec(compile(src, "<PIVOT2 A100 eval override>", "exec"), ns)
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def run(*args, **kwargs):
        stats.clear()
        out = ns["_run"](*args, **kwargs)
        if "effective_eval_batch" not in stats:
            raise RuntimeError("Missing evaluation provenance")
        out["metrics"]["pivot_boost"] = dict(
            stats,
            hardware_uuid=uuid,
            helper_sha256=digest,
            adapter_source_sha256=ADAPTER_SHA,
            training_and_reference_batches_unchanged=True,
        )
        return out

    with patch.object(adapter, "_check_gpu", check), patch.object(adapter, "_run", run):
        yield


def preflight(scale, batch):
    """Mirror scale.preflight via the actual remote worker and PEFT reload checks."""
    opts = dict(epochs=1, batch_size=2, accum=1, eval_batch_size=16, max_length=1536)
    prompts = {
        str(i): f"Trial {i}. " + "value " * (500 + i) + "\nA or B?"
        for i in range(max(16, min(batch, 64)))
    }
    tiny = [
        dict(prompt=v, choices=scale.ACTIONS, chosen="A", rejected="B")
        for v in list(prompts.values())[:2]
    ]
    result = {}
    for size in scale.POLICIES:
        with tempfile.TemporaryDirectory(prefix="a100-test-", dir=scale.ROOT / ".local") as tmp:

            def trial(name, train, parent=None, size=size):
                job = Path(tmp) / name
                dst = job / "ready"
                sha = scale.filehash(parent / "finished.json") if parent else None
                info = scale._inputs(size, "smoke", 89, train, prompts, opts, parent=sha)
                scale.save(dst / "input.json", info)
                scale.save(
                    job / "tasks.json",
                    dict(train=train, prompts=prompts, load=str(parent) if parent else None),
                )
                scale._worker(job)
                return dst, scale._load(dst, info, prompts, need_weights=True)

            dst, first = trial("fit", tiny)
            _, second = trial("reload", [], dst)
            m = scale.read(dst / "metrics.json")
            if m["optimizer_steps"] != 1 or m["trainable_params"] <= 0:
                raise RuntimeError(f"{size} preflight did not train")
            result[size] = dict(
                reload_max_error=scale._verify_reload(first, second),
                peak_bytes=m["peak_allocated_bytes"],
                audit=m["pivot_boost"],
                gpu=m["device"],
            )
            print(f"[A100] {size} preflight ok", flush=True)
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", nargs="?", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--uuid", required=True)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    if bool(a.job) == a.preflight or not UUID.fullmatch(a.uuid) or not 1 <= a.batch <= 256:
        p.error("Specify JOBDIR or --preflight, one full UUID, and a batch size in 1..256")
    os.umask(0o077)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=a.uuid,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    root = Path.cwd().resolve()
    sys.path.insert(0, str(root))
    from pivot import scale

    if scale.ROOT != root:
        raise RuntimeError("Run from the staged PIVOT2 root")
    with override(scale.adapter, a.uuid, a.batch):
        if a.preflight:
            preflight(scale, a.batch)
        else:
            job = a.job.resolve(strict=True)
            if (job / "ready" / "finished.json").exists():
                raise RuntimeError("The destination already contains a completed fit")
            scale._worker(job)
            m = scale.read(job / "ready" / "metrics.json")
            print("[A100] Finished", m["device"], m["pivot_boost"], flush=True)


if __name__ == "__main__":
    main()
