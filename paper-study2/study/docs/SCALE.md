# Policy training and model size

Every fit in the live experiment runs in its own subprocess on the RTX 3080. The coordinator selects the exact desktop UUID and suppresses Vulkan and HIP. The trainer checks the device name, SM 8.6 and BF16 support before allocating the model. It has no CPU fallback.

## Setup

Leave the original PIVOT directory beside PIVOT2, or point `PIVOT_PREVIOUS` to the original project. A previous training environment is eligible for reuse after its Python version, pinned packages, imports, CUDA build and dependency graph pass checks. The new project only reads this environment. Keep it available until the run ends. With the original setup, the only new large policy download should be the 1.5B checkpoint (3.09 GB). Local copies of both policy checkpoints take about 4.1 GB total, in addition to benchmark files, fit results and temporary builds.

For a fresh environment, have Python 3.11 or 3.12 with venv and ensurepip available, or install `uv` for a managed Python. The setup installs a private environment under `.local/venv` if needed. Principal versions include torch 2.8.0+cu128, transformers 4.57.3, tokenizers 0.22.1 and PEFT 0.18.0. The complete pin list is in `pivot/policy_setup.py`.

The model data come from the following immutable Hugging Face snapshots.

| Policy | Weight file size | Optional local source variable |
| --- | --- | --- |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) | 988,097,824 bytes | `PIVOT_POLICY_DIR` |
| [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) | 3,087,467,144 bytes | `PIVOT_POLICY_LARGE_DIR` |

Each source contains `config.json`, `tokenizer.json`, `tokenizer_config.json` and `model.safetensors`. Byte counts and SHA-256 values are checked before activation and again when loading. Downloads resume after interruptions. Local source overrides are optional and still require the matching checksums. No Hugging Face login is needed. The quantized GGUF used to generate measurement loads cannot be used for policy training.

## Estimator

Both instruction checkpoints use identical tokenizer files. A prompt is formatted as one user message plus the start of the assistant turn. The policy ranks six legal next-token logits. For a chosen and rejected letter, the log probability difference is exactly their logit difference, since both condition on the same prompt. The loss for each matched comparison is

```
d = logit(chosen) - logit(rejected)
loss = -log sigmoid(beta * (d_policy - d_reference))
```

Each fit builds its reference from the unmodified checkpoint. Only LoRA weights in the query and value projections receive updates. The fixed rank, learning rate, number of epochs, training order seed and optimizer parameters make this a comparison between two released instruction checkpoints under the same adaptation recipe. At rank eight, the 0.5B checkpoint has 540,672 trainable parameters and the 1.5B checkpoint has 1,089,536. The hidden widths and layer counts also differ. Two model sizes do not identify a scaling law or isolate parameter count from pretraining history.

The GPU implementation uses BF16 base weights, gradient checkpointing, zero dropout, deterministic PyTorch operations and disabled TF32. The evaluation batch size is capped at 12,288 padded tokens and uses left padding with explicit masks and position IDs. No prompt is truncated. Each training mini-batch has at most two prompts by default. Keep the RTX 3080 idle during the live run.

## Checks and recovery

The GPU preflight runs an optimizer step and reloads the adapter in a separate subprocess for each model. The reload must be active, frozen, contain nonzero LoRA output weights, and match every saved tensor. For the repeated test prompts the maximum allowable logit difference is about one BF16 rounding interval, with absolute tolerance bounded between 0.015625 and 0.125. Any nonzero drift is logged. These disposable prompts are separate from the study.

Each completed fit commits an input manifest, six logits per evaluation ID, metrics, separate local PEFT weights and checksums under `runs/<id>/fits/<size>/<method>/<seed>/`. Re-running in place reuses a fit only after its inputs and digests pass. A fit interrupted before commit restarts from the original checkpoint. Rerun the same command with the same project after freeing memory or restoring network access. For a corrupt cached file, preserve that file separately and let setup recover the exact pinned artifact.

Frozen scoring can use `pivot.scale.rescore(rd, size, method, seed, prompts, tag)` on new prompt dictionaries without another optimizer step. The tagged outputs record the parent fit hash. Portable replay checks the original training examples, evaluation prompts, stored scores and metrics without needing the original weights. It verifies stored decisions and provenance, and does not reproduce a training trajectory. Retain local adapters if an independent weight-level check or a new evaluation will be needed.
