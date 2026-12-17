"""Pinned two-size Qwen2.5 policy fits. Ordinary Python coordinates a private GPU subprocess.

No autoloaded model code. No inspection of test rewards. A checkpoint is committed
only after all six action scores have been saved for every requested example.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import adapter
from . import hardware
from . import policy_setup as setup
from .common import ROOT, digest, filehash, lock, log, read, save

# File sizes and checksums from the corresponding immutable HF revisions.
# Both models use the same tokenizer and chat template.
POLICIES = {
    "0.5B": (setup.REPO, setup.REVISION, setup.FILES),
    "1.5B": (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        {
            "config.json": (660, "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670"),
            "tokenizer_config.json": setup.FILES["tokenizer_config.json"],
            "tokenizer.json": setup.FILES["tokenizer.json"],
            "model.safetensors": (
                3087467144,
                "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
            ),
        },
    ),
}
ACTIONS = "ABCDEF"
WEIGHTS = ("adapter_config.json", "adapter_model.safetensors")
FILES = ("input.json", "metrics.json", "predictions.json", "finished.json")


def policy_id(size):
    repo, revision, files = POLICIES[size]
    return dict(repo=repo, revision=revision, sha256={name: spec[1] for name, spec in files.items()})


def _verified_model(folder, size):
    """Only the exact config, tokenizer files and one safe weight file can be loaded."""
    files = POLICIES[size][2]
    if (not folder.is_dir() or folder.is_symlink()
            or {f.name for f in folder.iterdir()} != set(files)
            or any(f.is_symlink() for f in folder.iterdir())):
        raise RuntimeError(f"Unexpected or missing {size} policy files in {folder}")
    for name, spec in files.items():
        setup._verify(folder / name, *spec)


def _model(base, previous, size, install):
    folder = base / ("policy-" + size)
    folder.mkdir(exist_ok=True)
    repo, revision, files = POLICIES[size]
    allowed = set(files) | {k + ".part" for k in files}
    if folder.is_symlink() or any(p.is_symlink() or p.name not in allowed for p in folder.iterdir()):
        raise RuntimeError(f"Unexpected policy files in {folder}. Move the folder aside and rerun.")
    key = "PIVOT_POLICY_DIR" if size == "0.5B" else "PIVOT_POLICY_LARGE_DIR"
    src = os.environ.get(key)
    prior = previous / "qwen-policy"
    for name, spec in files.items():
        dest = folder / name
        if dest.exists():
            setup._verify(dest, *spec)
            continue
        if not install:
            raise RuntimeError(f"Run setup first. Missing {dest}")
        source = Path(src).expanduser() / name if src else None
        if source is None and (prior / name).is_file() and setup.FILES.get(name) == spec:
            if (prior / name).stat().st_size == spec[0] and filehash(prior / name) == spec[1]:
                source = prior / name
        part = dest.with_suffix(dest.suffix + ".part")
        if source is not None:
            setup._verify(source, *spec)
            shutil.copyfile(source, part)
        else:
            try:
                setup._download(name, part, spec[0], repo=repo, revision=revision)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Could not download {repo}/{name}. Retry or set {key} to a local snapshot "
                    f"of revision {revision}. See docs/SCALE.md"
                ) from exc
        try:
            setup._verify(part, *spec)
        except RuntimeError:
            part.unlink(missing_ok=True)
            raise
        part.replace(dest)
    _verified_model(folder, size)
    return folder


def _existing(env, venv):
    """Inspect a compatible environment without installing into it."""
    if venv.is_symlink() or not (venv / "pyvenv.cfg").is_file():
        return None
    try:
        py = venv / "bin" / "python"
        version, deps = setup._versions(venv, env)
        if any(deps.get(k) != v for k, v in setup.PINS.items()):
            return None
        setup._cmd([py, "-B", "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
                    "check"], env, capture=True)
        setup._cmd([py, "-B", "-I", "-c",
                    "import torch, peft; from transformers import Qwen2ForCausalLM; "
                    "assert torch.version.cuda == '12.8'"], env)
        return version, deps
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError):
        return None


def prepare(install=True):
    """Provision or check both policies, returning only portable provenance."""
    base = ROOT / ".local"
    base.mkdir(exist_ok=True)
    previous = Path(os.getenv("PIVOT_PREVIOUS") or ROOT.parent / "PIVOT").expanduser().resolve() / ".local"
    with lock(base / "policy-setup.lock"):
        with tempfile.TemporaryDirectory(prefix="pip-", dir=base) as tmp:
            env = setup._setup_env(tmp)
            env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_DISABLE_TELEMETRY="1")
            for venv in [base / "venv", previous / "venv"]:
                found = _existing(env, venv)
                if found:
                    version, deps = found
                    log("[policy] Reusing verified training environment", venv)
                    break
            else:
                if not install:
                    raise RuntimeError("No compatible training environment. Run setup first.")
                venv = base / "venv"
                version, deps = setup._ensure_venv(base, env)
        paths = {k: str(_model(base, previous, k, install)) for k in POLICIES}
        info = dict(policies={k: policy_id(k) for k in POLICIES}, python=version, versions=deps)
        save(base / "scale.json", dict(executable=str(venv / "bin" / "python"), paths=paths,
                                       identity=info))
        log("[policy] Verified both Qwen checkpoints")
        return info


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", value):
        raise ValueError("Invalid fit or evaluation name")
    return value


def _dest(rd, size, method, seed):
    if size not in POLICIES or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Invalid model size or random seed")
    return Path(rd) / "fits" / size / _name(method) / str(seed)


def _inputs(size, method, seed, train, prompts, opts, *, parent=None):
    if not isinstance(prompts, dict) or not prompts or any(
        not isinstance(k, str) or not k for k in prompts
    ):
        raise ValueError("Expected nonempty mapping of case IDs to public prompts")
    if method == "base" or parent is not None:
        if train:
            raise ValueError("Base or frozen evaluation cannot train")
    elif not train:
        raise ValueError("Non-base DPO fit has no training examples")
    if opts.get("mode") == "bandit":
        raise ValueError("This suite requires paired DPO training")
    cfg = adapter._validate(train, prompts.values(), opts)
    for sample in train:
        if set(sample["choices"]) != set(ACTIONS):
            raise ValueError("PIVOT2 uses six legal actions A-F for DPO")
    return dict(size=size, checkpoint=policy_id(size), method=method, seed=seed,
                n_train=len(train), train_sha256=digest(train), config=cfg,
                keys="ABCDEF", n_eval=len(prompts), eval_sha256=digest(prompts),
                parent=parent)


def _check_scores(scores, prompts):
    if not isinstance(scores, dict) or scores.keys() != prompts.keys():
        raise ValueError("Prediction case IDs differ from evaluation inputs")
    for row in scores.values():
        if (not isinstance(row, list) or len(row) != 6 or
                any(type(v) not in (int, float) or not math.isfinite(v) for v in row)):
            raise ValueError("Missing or invalid A-F logits")


def _weights(dst):
    folder = dst / "adapter"
    if folder.is_symlink() or set(p.name for p in folder.iterdir()) != set(WEIGHTS):
        raise ValueError("Unexpected adapter contents")
    if any((folder / key).is_symlink() for key in WEIGHTS):
        raise ValueError("Unexpected adapter symlink")
    return {key: filehash(folder / key) for key in WEIGHTS}


def _check(dst, expected, need_weights=False):
    done = read(dst / "finished.json")
    if read(dst / "input.json") != expected:
        raise ValueError(f"Fit inputs changed at {dst}. Use a fresh run tag.")
    for filename in FILES[:-1]:
        if done[filename] != filehash(dst / filename):
            raise ValueError(f"Altered {filename} in {dst}")
    weights = done["adapter"]
    if expected["n_train"]:
        if (set(weights) != set(WEIGHTS)
                or not all(re.fullmatch("[a-f0-9]{64}", h) for h in weights.values())):
            raise ValueError("Invalid frozen adapter hashes")
        if need_weights or (dst / "adapter").exists():
            if _weights(dst) != weights:
                raise ValueError("Adapter changed after training")
    elif weights:
        raise ValueError("Unexpected adapter for scoring-only run")
    metrics = read(dst / "metrics.json")
    for field in ("n_train", "n_eval", "seed", "config"):
        if metrics[field] != expected[field]:
            raise ValueError(f"Fit metadata mismatch for {field}")
    return done


def _load(dst, expected, prompts, need_weights=False):
    _check(dst, expected, need_weights)
    scores = read(dst / "predictions.json")
    _check_scores(scores, prompts)
    return scores


def _execute(dst, info, train, prompts, source=None):
    """Only training examples and evaluation prompts enter the isolated subprocess."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with lock(ROOT / ".local" / "scale.lock"):
        if dst.exists():
            out = _load(dst, info, prompts, need_weights=True)
            log("[policy] Already verified", dst.name, info["method"], info["size"])
            return out
        local = read(ROOT / ".local" / "scale.json")
        size = info["size"]
        if local["identity"]["policies"][size] != policy_id(size):
            raise RuntimeError("Different policy manifests. Run setup.")
        log("[RTX 3080]", size, info["method"], "seed", info["seed"],
            "training pairs", len(train), "evaluation prompts", len(prompts))
        gpu, = hardware.discover("desktop")
        env = hardware.gpu_env(gpu)
        for k in ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONOPTIMIZE"]:
            env.pop(k, None)
        env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
        with tempfile.TemporaryDirectory(prefix=".fit-", dir=dst.parent) as tmp:
            job = Path(tmp).resolve()
            stage = job / "ready"
            stage.mkdir()
            save(stage / "input.json", info)
            save(job / "tasks.json", dict(train=train, prompts=prompts,
                                          load=str(source.resolve()) if source is not None else None))
            subprocess.run([local["executable"], "-B", "-s", "-m", "pivot.scale", str(job)],
                           env=env, cwd=ROOT, check=True, stdin=subprocess.DEVNULL)
            _load(stage, info, prompts, need_weights=True)
            stage.replace(dst)
    return _load(dst, info, prompts, need_weights=True)


def _worker(job):
    local = read(ROOT / ".local" / "scale.json")
    stage = job / "ready"
    info, tasks = read(stage / "input.json"), read(job / "tasks.json")
    model = Path(local["paths"][info["size"]])
    _verified_model(model, info["size"])
    prompts = tasks["prompts"]
    keys = sorted(prompts)
    train = tasks["train"]
    if info != _inputs(info["size"], info["method"], info["seed"], train, prompts,
                       info["config"], parent=info["parent"]):
        raise ValueError("Training or evaluation inputs changed")
    adapter_path = None
    if tasks["load"] is not None:
        src = Path(tasks["load"])
        if filehash(src / "finished.json") != info["parent"]:
            raise ValueError("Parent checkpoint changed")
        if info["method"] != "base":
            if _weights(src) != read(src / "finished.json")["adapter"]:
                raise ValueError("Frozen adapter hash mismatch")
            adapter_path = src / "adapter"
    result = adapter.fit_and_score(
        str(model), train, [prompts[k] for k in keys], info["seed"],
        str(stage / "adapter"), info["config"], load_dir=adapter_path,
    )
    if any(result["metrics"]["versions"][k] != setup.PINS[k]
           for k in ("torch", "transformers", "peft")):
        raise RuntimeError("Unexpected training package versions")
    scores = {k: [row[c] for c in ACTIONS] for k, row in zip(keys, result["scores"], strict=True)}
    _check_scores(scores, prompts)
    save(stage / "predictions.json", scores)
    save(stage / "metrics.json", result["metrics"])
    if train:
        # Keep a portable PEFT checkpoint without absolute paths or a generated model card.
        (stage / "adapter/README.md").unlink(missing_ok=True)
        config = stage / "adapter/adapter_config.json"
        save(config, {**read(config), "base_model_name_or_path": info["checkpoint"]["repo"]})
    done = {k: filehash(stage / k) for k in FILES[:-1]}
    done["adapter"] = _weights(stage) if train else {}
    save(stage / "finished.json", done)


def fit(rd, size, method, seed, train, prompts, opts):
    """Train one policy or load its exact completed run. Returns case_id -> [A..F]."""
    dst = _dest(rd, size, method, seed)
    info = _inputs(size, method, seed, train, prompts, opts)
    return _execute(dst, info, train, prompts)


def replay(rd, size, method, seed, train, prompts, opts):
    """Verify the archived fit and return logits. No dependency install, weights or GPU."""
    dst = _dest(rd, size, method, seed)
    return _load(dst, _inputs(size, method, seed, train, prompts, opts), prompts)


def _second(rd, size, method, seed, prompts, tag, offline):
    src = _dest(rd, size, method, seed)
    dst = src / "extra" / _name(tag)
    original = read(src / "input.json")
    if (original["size"], original["method"], original["seed"], original["checkpoint"]) != (
        size, method, seed, policy_id(size)
    ):
        raise ValueError("Wrong parent policy for frozen evaluation")
    _check(src, original, need_weights=not offline)
    info = _inputs(size, method, seed, [], prompts, original["config"],
                   parent=filehash(src / "finished.json"))
    return _load(dst, info, prompts) if offline else _execute(dst, info, [], prompts, src)


def rescore(rd, size, method, seed, prompts, tag):
    """Apply an already-trained adapter to a separate frozen evaluation set."""
    return _second(rd, size, method, seed, prompts, tag, False)


def rescore_replay(rd, size, method, seed, prompts, tag):
    return _second(rd, size, method, seed, prompts, tag, True)


def _verify_reload(a, b):
    """Permit minor BF16 rounding drift but never large differences or missing cases."""
    _check_scores(b, a)
    _check_scores(a, b)
    diffs = [(abs(x - y), max(.015625, min(.125, max(abs(x), abs(y)) / 128)))
             for k in a for x, y in zip(a[k], b[k])]
    worst = max(delta for delta, _ in diffs)
    if any(delta > tolerance for delta, tolerance in diffs):
        raise RuntimeError(f"Excessive adapter reload drift. Max absolute logit error {worst:.6g}")
    if worst:
        log("[RTX 3080] Warning: small BF16 drift after exact adapter reload, "
            f"max absolute logit error {worst:.6g}")
    return worst


def preflight():
    """Fresh real GPU optimization and separate-process adapter reload before long jobs."""
    opts = dict(epochs=1, batch_size=2, accum=1, eval_batch_size=16, max_length=1536)
    prompts = {str(i): f"Trial {i}. " + "value " * (500 + i) + "\nA or B?" for i in range(16)}
    tiny = [dict(prompt=v, choices=ACTIONS, chosen="A", rejected="B")
            for v in list(prompts.values())[:2]]
    peaks = {}
    for size in POLICIES:
        with tempfile.TemporaryDirectory(dir=ROOT / ".local", prefix="preflight-") as tmp:
            a = fit(tmp, size, "smoke", 89, tiny, prompts, opts)
            b = rescore(tmp, size, "smoke", 89, prompts, "repeat")
            _verify_reload(a, b)
            metrics = read(_dest(tmp, size, "smoke", 89) / "metrics.json")
            if metrics["optimizer_steps"] != 1 or metrics["trainable_params"] <= 0:
                raise RuntimeError(f"{size} policy did not train")
            peaks[size] = metrics["peak_allocated_bytes"]
            log("[RTX 3080]", size, "preflight and reload passed, peak MiB", peaks[size] // 2**20)
    return peaks


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Use the project launcher")
    _worker(Path(sys.argv[1]))
