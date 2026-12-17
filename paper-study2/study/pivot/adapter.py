"""Single-token preference and contextual bandit training of a Qwen2.5 policy.

Each pair shares the same history. For each model, subtracting the two action
log probabilities exactly cancels the softmax normalizer, including when
normalization is limited to the legal subset of A..P. No language-model
completion tokens are used as supervision. DPO uses offline pairs. The bandit
arm uses REINFORCE, observing only the sampled action's measured replay reward.
Only the public fit_and_score entry point is used by the experiment runner.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import string
from pathlib import Path

LETTERS = string.ascii_uppercase[:16]
DEFAULTS = dict(
    rank=8,
    alpha=16,
    lr=1e-4,
    beta=0.2,
    epochs=2,
    batch_size=2,
    accum=8,
    eval_batch_size=4,
    max_length=2048,
)
_UUID = re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I)


def _validate(samples, prompts, opts):
    cfg = {k: opts.get(k, v) for k, v in DEFAULTS.items()}
    for key, default in DEFAULTS.items():
        x = cfg[key]
        if isinstance(default, int):
            ok = type(x) is int and x > 0
        else:
            ok = type(x) in (float, int) and math.isfinite(x) and x > 0
        if not ok:
            raise ValueError(f"Invalid adapter setting {key}={x!r}")
    cfg["mode"] = "bandit" if opts.get("mode") == "bandit" else "dpo"
    for i, pair in enumerate(samples):
        choices = pair["choices"]
        if (
            not isinstance(choices, (list, tuple, str))
            or not all(isinstance(c, str) and len(c) == 1 and c in LETTERS for c in choices)
            or len(choices) < 2
            or len(set(choices)) != len(choices)
        ):
            raise ValueError(f"Training pair {i} needs distinct legal actions from A..P")
        if cfg["mode"] == "bandit":
            # Do not inspect unobserved reward values.
            if "rewards" not in pair:
                raise ValueError("Bandit context lacks a reward lookup")
            continue
        if (
            pair["chosen"] == pair["rejected"]
            or pair["chosen"] not in list(choices)
            or pair["rejected"] not in list(choices)
        ):
            raise ValueError(f"Training pair {i} has invalid or identical actions")
    if any(
        not isinstance(p, str) or not p.strip() for p in [s["prompt"] for s in samples] + list(prompts)
    ):
        raise ValueError("Expected nonempty user prompts")
    return cfg


def _check_visibility():
    """Require a single selector in a child launched by hardware.gpu_env."""
    backend = os.environ.get("PIVOT_TRAIN_BACKEND")
    if backend == "cuda":
        if not _UUID.fullmatch(os.environ.get("CUDA_VISIBLE_DEVICES", "")):
            raise RuntimeError("Training requires one isolated CUDA device UUID")
    elif backend == "rocm":
        if not re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*)", os.environ.get("ROCR_VISIBLE_DEVICES", "")):
            raise RuntimeError("Training requires one isolated ROCm device")
    else:
        raise RuntimeError("Launch training through the coordinator with a selected GPU")
    return backend


def _check_gpu(torch):
    from .hardware import check_training_device

    backend = _check_visibility()
    # PyTorch uses torch.cuda for both CUDA and HIP builds.
    runtime = "rocm" if getattr(torch.version, "hip", None) else "cuda" if torch.version.cuda else None
    if runtime != backend:
        raise RuntimeError(f"Expected a {backend} PyTorch build. Check PIVOT_POLICY_PYTHON.")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Training needs exactly one visible GPU")
    check_training_device(torch)


def _gpu_dtype(torch):
    """Prefer native BF16 where supported. FP32 remains on the selected GPU."""
    requested = os.environ.get("PIVOT_TRAIN_DTYPE", "auto").lower()
    if requested == "fp32":
        return torch.float32
    if requested not in ("auto", "bf16"):
        raise ValueError("PIVOT_TRAIN_DTYPE must be auto, fp32 or bf16")
    probe = getattr(torch.cuda, "is_bf16_supported", None)
    try:
        available = probe is not None and probe(including_emulation=False)
    except TypeError:  # Older PyTorch releases lacked the keyword.
        available = probe()
    if available:
        return torch.bfloat16
    if requested == "bf16":
        raise RuntimeError("BF16 training requested but unavailable on this GPU")
    return torch.float32


def _encode(tokenizer, prompt, limit):
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        truncation=False,
    )
    if not ids or len(ids) > limit:
        raise ValueError(
            f"Chat prompt has {len(ids)} tokens, must be 1..{limit}. "
            "No truncation. Adjust max_length or reduce prompt size."
        )
    return ids


def _label_tokens(tokenizer):
    result = []
    for label in LETTERS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1 or ids[0] in result or tokenizer.decode(ids) != label:
            raise ValueError(f"Tokenizer does not support a unique one-token action {label}")
        result.append(ids[0])
    return result


def _chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _batch(torch, sequences, pad_id, device):
    # Left pad, so logits_to_keep=1 always selects the last real token.
    width = max(map(len, sequences))
    ids = [[pad_id] * (width - len(row)) + row for row in sequences]
    masks = [[0] * (width - len(row)) + [1] * len(row) for row in sequences]
    mask = torch.tensor(masks, dtype=torch.long, device=device)
    return dict(
        input_ids=torch.tensor(ids, dtype=torch.long, device=device),
        attention_mask=mask,
        position_ids=(mask.cumsum(-1) - 1).clamp_min_(0),
    )


def _bandit_loss(torch, scores, samples, idx, epoch, rng, draws, running_sum):
    """Sample once per context. The baseline excludes the current draw."""
    masks = [[c in samples[i]["choices"] for c in LETTERS] for i in idx]
    legal = torch.tensor(masks, device=scores.device)
    logp = scores.masked_fill(~legal, -math.inf).log_softmax(dim=-1)
    weights = logp.detach().exp().cpu().tolist()
    actions, advantages = [], []
    for row, i in enumerate(idx):
        baseline = running_sum / len(draws) if draws else 0.0
        options = [a for a, allow in enumerate(masks[row]) if allow]
        selected = rng.choices(options, weights=[weights[row][a] for a in options])[0]
        action = LETTERS[selected]
        reward = float(samples[i]["rewards"][action])
        if not math.isfinite(reward):
            raise ValueError(f"Non-finite reward at sample {i}, action {action}")
        draws.append(
            dict(
                epoch=epoch,
                sample=i,
                action=action,
                reward=reward,
                baseline=baseline,
                probability=weights[row][selected],
            )
        )
        running_sum += reward
        actions.append([selected])
        advantages.append(reward - baseline)
    selected_logp = logp.gather(1, torch.tensor(actions, device=scores.device)).squeeze(1)
    loss = -(selected_logp * torch.tensor(advantages, device=scores.device)).sum()
    return loss, running_sum


def _verify_adapter(model, load_dir):
    """Verify the loaded LoRA tensors themselves, independently of evaluation logits."""
    import peft
    import torch
    from safetensors.torch import load_file

    status = model.get_model_status()
    if (status.enabled is not True or status.active_adapters != ["default"]
            or status.trainable_params or status.merged_adapters):
        raise RuntimeError("Expected one active, unmerged, frozen LoRA adapter")
    reference = load_file(str(Path(load_dir) / "adapter_model.safetensors"), device="cpu")
    loaded = peft.get_peft_model_state_dict(model, save_embedding_layers=False)
    if not reference or loaded.keys() != reference.keys():
        raise RuntimeError("Incomplete frozen LoRA adapter")
    for key, expected in reference.items():
        if not torch.equal(loaded[key].detach().cpu(), expected) or not torch.isfinite(expected).all():
            raise RuntimeError(f"LoRA values changed during reload at {key}")
    if not any(v.count_nonzero().item() for k, v in reference.items() if "lora_B." in k):
        raise RuntimeError("Reloaded LoRA has no nonzero output weights")


def _run(model_path, samples, eval_prompts, seed, save_dir, cfg, device, *, load_dir=None):
    """Shared CPU-fixture and GPU implementation. The public API never falls back."""
    import peft
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen2ForCausalLM

    if load_dir is not None and samples:
        raise ValueError("Cannot train while evaluating a frozen adapter")
    base = Path(model_path).resolve(strict=True)
    if not base.is_dir() or json.loads((base / "config.json").read_text())["model_type"] != "qwen2":
        raise ValueError("Supply a local Qwen2.5 Instruct Transformers checkpoint")
    use_gpu = device == "cuda:0"
    if use_gpu:
        _check_gpu(torch)
        torch.cuda.reset_peak_memory_stats(0)
    elif device != "cpu":
        raise RuntimeError("Unexpected device")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    tokenizer = AutoTokenizer.from_pretrained(
        str(base),
        local_files_only=True,
        trust_remote_code=False,
        use_fast=True,
    )
    pad_id = tokenizer.pad_token_id
    if pad_id is None or not tokenizer.chat_template:
        raise ValueError("Checkpoint needs a chat template and pad token")
    token_ids = _label_tokens(tokenizer)
    train_prompts = [s["prompt"] for s in samples]
    prompts = dict.fromkeys(train_prompts + list(eval_prompts))
    encoded = {q: _encode(tokenizer, q, cfg["max_length"]) for q in prompts}
    max_tokens = max(map(len, encoded.values()), default=0)
    dtype = _gpu_dtype(torch) if use_gpu else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(
        str(base),
        local_files_only=True,
        use_safetensors=True,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    if max_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt exceeds the model context window")
    if model.config.attention_dropout != 0.0:
        raise ValueError("This policy protocol requires zero attention dropout")
    model.config.use_cache = False
    model.requires_grad_(False)
    model.to(device)
    if load_dir is not None:
        model = peft.PeftModel.from_pretrained(
            model, str(load_dir), local_files_only=True, is_trainable=False,
            autocast_adapter_dtype=True,
        )
        model.eval()
        _verify_adapter(model, load_dir)
    labels = torch.tensor(token_ids, dtype=torch.long, device=device)

    def logits(batch):
        data = _batch(torch, [encoded[p] for p in batch], pad_id, device)
        out = model(**data, use_cache=False, logits_to_keep=1, return_dict=True)
        return out.logits[:, -1, :].index_select(1, labels).float()

    @torch.no_grad()
    def infer(inputs):
        model.eval()
        by_length = sorted(dict.fromkeys(inputs), key=lambda k: len(encoded[k]))
        cache = {}
        # Bound padded tokens as well as batch size to limit peak memory.
        limit = cfg["eval_batch_size"]
        if use_gpu and by_length:
            limit = min(limit, max(1, 12288 // len(encoded[by_length[-1]])))
        next_log = 0
        for batch in _chunks(by_length, limit):
            if use_gpu and len(cache) >= next_log:
                print(f"[policy] Scoring {len(cache)} / {len(by_length)} prompts", flush=True)
                next_log += 256
            scores = logits(batch).cpu()
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError("Non-finite policy logits")
            cache.update(zip(batch, scores.tolist()))
        return [cache[p] for p in inputs]

    bandit = cfg["mode"] == "bandit"
    metrics = {
        "method": ("bandit_reinforce" if bandit else "single_token_dpo") if samples else "unadapted",
        "seed": seed,
        "config": cfg,
        "n_pairs": 0 if bandit else len(samples),
        "n_train": len(samples),
        "n_eval": len(eval_prompts),
        "max_prompt_tokens": max_tokens,
        "versions": {
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "dtype": str(dtype),
        "device": torch.cuda.get_device_name(0) if use_gpu else "test-cpu",
        "trainable_params": 0,
        "optimizer_steps": 0,
        "epoch_losses": [],
    }
    if load_dir is not None:
        metrics["method"] = "frozen_adapter"
    if samples and not bandit:
        # Compute reference once with the unmodified, frozen base weights.
        ref = infer(train_prompts)
        pref = [(LETTERS.index(row["chosen"]), LETTERS.index(row["rejected"])) for row in samples]

        def margins(scores):
            return [s[a] - s[b] for s, (a, b) in zip(scores, pref)]

        reference = margins(ref)
        metrics["reference_preference_accuracy"] = sum(v > 0 for v in reference) / len(pref)
    if samples:
        if bandit:
            metrics.update(draws=[], epoch_rewards=[])
            draw_rng = random.Random(seed + 1931)
            reward_sum = 0.0
        lora = peft.LoraConfig(
            task_type=peft.TaskType.CAUSAL_LM,
            target_modules=["q_proj", "v_proj"],
            inference_mode=False,
            r=cfg["rank"],
            lora_alpha=cfg["alpha"],
            lora_dropout=0.0,
            bias="none",
        )
        model = peft.get_peft_model(model, lora, autocast_adapter_dtype=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        params = [p for p in model.parameters() if p.requires_grad]
        if not params or any(
            "lora_" not in name for name, p in model.named_parameters() if p.requires_grad
        ):
            raise RuntimeError("Expected only LoRA parameters to be trainable")
        metrics["trainable_params"] = sum(p.numel() for p in params)
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0, foreach=False)
        model.train()
        order = list(range(len(samples)))
        for epoch in range(cfg["epochs"]):
            rng.shuffle(order)
            total = torch.zeros((), device=device)
            for group in _chunks(order, cfg["batch_size"] * cfg["accum"]):
                optimizer.zero_grad(set_to_none=True)
                for idx in _chunks(group, cfg["batch_size"]):
                    scores = logits([train_prompts[i] for i in idx])
                    if bandit:
                        loss, reward_sum = _bandit_loss(
                            torch, scores, samples, idx, epoch, draw_rng, metrics["draws"], reward_sum
                        )
                    else:
                        pair_ids = torch.tensor([pref[i] for i in idx], dtype=torch.long, device=device)
                        pair_scores = scores.gather(1, pair_ids)
                        ref_margin = torch.tensor([reference[i] for i in idx], device=device)
                        delta = pair_scores[:, 0] - pair_scores[:, 1] - ref_margin
                        loss = -torch.nn.functional.logsigmoid(cfg["beta"] * delta).sum()
                    total.add_(loss.detach())
                    # Last accumulation window may contain fewer examples.
                    (loss / len(group)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True, foreach=False)
                optimizer.step()
                metrics["optimizer_steps"] += 1
                if use_gpu and metrics["optimizer_steps"] % 20 == 0:
                    print(
                        f"[policy] Epoch {epoch + 1}/{cfg['epochs']}, step {metrics['optimizer_steps']}",
                        flush=True,
                    )
            mean_loss = total.item() / len(samples)
            if not math.isfinite(mean_loss):
                raise FloatingPointError("Non-finite training loss")
            metrics["epoch_losses"].append(mean_loss)
            if bandit:
                recent = metrics["draws"][-len(samples) :]
                metrics["epoch_rewards"].append(sum(x["reward"] for x in recent) / len(samples))
        if not bandit:
            final = margins(infer(train_prompts))
            metrics["training_preference_accuracy"] = sum(v > 0 for v in final) / len(final)
            gain = [a - b for a, b in zip(final, reference)]
            metrics["mean_margin_gain"] = sum(gain) / len(gain)
            metrics["fraction_positive_gain"] = sum(v > 0 for v in gain) / len(gain)
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_dir), safe_serialization=True, save_embedding_layers=False)

    result = [dict(zip(LETTERS, row)) for row in infer(eval_prompts)]
    if use_gpu:
        metrics["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
    return {"scores": result, "metrics": metrics}


def fit_and_score(
    model_path: str, samples: list[dict], eval_prompts: list[str], seed: int, save_dir: str, opts: dict,
    *, load_dir=None,
) -> dict:
    """Train a fresh adapter or an unmodified baseline if samples is empty.

    Invoke in a dedicated process with one isolated CUDA or ROCm device.
    Training and evaluation use the same tokenizer-supplied chat template.
    Scores are raw next-token logits. The caller must mask to legal choices.
    """
    cfg = _validate(samples, eval_prompts, opts)
    _check_visibility()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    import torch

    _check_gpu(torch)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        return _run(model_path, samples, eval_prompts, seed, save_dir, cfg, "cuda:0", load_dir=load_dir)
    finally:
        gc.collect()
        torch.cuda.empty_cache()
