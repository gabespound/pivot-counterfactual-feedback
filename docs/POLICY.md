# Desktop policy training

Run the project’s normal setup first. To prepare or recheck only the desktop policy, use the following from the PIVOT root on the RTX 3080 host.

```bash
python3 -m pivot.policy_setup
.local/venv/bin/python -m unittest discover -s tests -p 'test_adapter.py' -v
```

Setup hides all accelerators while installing packages, checking imports and validating files. The unit tests use a tiny randomly initialized Qwen2 model on the CPU. The experiment’s policy worker accepts only a single RTX 3080 selected by full physical GPU UUID. It checks the CUDA runtime, device name, compute capability and BF16 support. It never falls back to another GPU or the CPU.

## Prerequisites

- Linux x86-64. The launcher needs Python 3.10 or later. Policy setup looks for Python 3.11 or 3.12 with `venv` and `ensurepip`. With newer CachyOS Python, install the `uv` package if neither version is available. Setup can use `uv venv --no-project --managed-python --python 3.11 --seed` to create the project environment.
- An NVIDIA driver supporting CUDA 12.8. The training wheel brings CUDA runtime libraries. Building the separate CUDA llama.cpp server may also need the toolkit. See [INSTALL.md](INSTALL.md).
- Budget roughly 20 GB free on the desktop for setup and temporary files, plus the separate server build and experiment data. The pip cache can also grow in the user cache directory. Setup uses a private temporary directory under `.local` to avoid large downloads in a RAM-backed `/tmp`.
- First-time automatic setup needs HTTPS to the official PyTorch wheel index, PyPI, Hugging Face and their file hosts. Managed Python may require downloads by uv. No API key is used.

## Exact checkpoint and local recovery

The policy uses [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) from revision `7ae557604adf67be50417f59c2c2f167def9a775`. The model used for timing and judging is a separate GGUF. Setup verifies sizes and SHA-256 values for `config.json`, `tokenizer_config.json`, `tokenizer.json`, and `model.safetensors`. The hashes are in `pivot/policy_setup.py`. It copies only those four files into `.local/qwen-policy`. The training process uses local safe tensors and the local tokenizer, with remote custom code disabled.

If those exact files already exist in a Hugging Face snapshot directory, provide its location when running setup.

```bash
export PIVOT_POLICY_DIR=/absolute/path/to/pinned/snapshot
python3 -m pivot.policy_setup
```

Unset `PIVOT_POLICY_DIR` after a successful copy if that source directory will be unavailable. Cached files are verified on every setup. Interrupted HTTP downloads leave a resumable `.part` file. If a digest is wrong, move that specific stale file aside and rerun. Do the same for unexpected files inside `.local/qwen-policy`. Changing the weights or tokenizer changes the study.

The installation records package versions, Python version, model revision and hashes in `.local/policy.json`. Keep this file local because it includes the absolute model path. The project uses a dedicated `.local/venv`. It leaves system and conda environments alone. If an existing project environment is damaged, has a different Python ABI, or contains incompatible optional packages, move `.local/venv` aside before repeating setup. Resume an existing study only with matching provenance.

## Offline provisioning

Once the environment and checkpoint have been staged successfully, repeating setup with the same pins needs no network. For an air-gapped desktop, run these commands on a connected Linux x86-64 host with the same Python minor version as the target. Use a recent pip.

```bash
python3.11 -m pip download --only-binary=:all: --dest wheelhouse \
    --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
python3.11 -m pip download --only-binary=:all: --dest wheelhouse \
    --find-links wheelhouse 'torch==2.8.0+cu128' transformers==4.57.3 \
    tokenizers==0.22.1 peft==0.18.0 accelerate==1.12.0 \
    huggingface-hub==0.36.0 safetensors==0.6.2 numpy==2.2.6
```

Transfer the wheelhouse and pinned model snapshot yourself. In a fresh project directory on the desktop, run the following.

```bash
python3.11 -m venv .local/venv
.local/venv/bin/python -m pip install --no-index --find-links /absolute/path/to/wheelhouse \
    'torch==2.8.0+cu128' transformers==4.57.3 tokenizers==0.22.1 \
    peft==0.18.0 accelerate==1.12.0 huggingface-hub==0.36.0 \
    safetensors==0.6.2 numpy==2.2.6
PIVOT_POLICY_DIR=/absolute/path/to/pinned/snapshot python3 -m pivot.policy_setup
```

## What the learner does

Each prompt goes through the checkpoint’s native chat template with an assistant prefix. The model returns next-token logits for the individual letter tokens. The runner selects only from legal actions. This trains a discrete decision policy and does not generate free-form justifications. The learner adapts the query and value projections with LoRA. At rank 8 the 0.5B model has 540,672 trainable parameters. The base weights stay frozen.

- **Preference training** uses offline direct preference optimization. Each pair shares a prompt. The chosen-minus-rejected logit gap equals the log probability gap because the normalizers cancel. The loss is the negative log sigmoid of beta times the difference between the adapted and frozen base gaps.
- **Bandit training** draws one legal action from the current softmax policy for each presented context. Only the sampled reward contributes to its REINFORCE update. The baseline is the mean of previously observed rewards, beginning at zero. Each draw records its epoch, sample index, action, probability, reward and baseline. A training row may be revisited in another epoch with the same replay environment. This is a one-step contextual bandit.
- **Baseline** uses the frozen checkpoint and no training rows. Policy scores never use the evaluation outcomes. Saved adapters contain no base weights.

The GPU worker uses BF16, gradient checkpointing, deterministic PyTorch kernels, fixed seeds and a maximum prompt length that fails explicitly on overflow. If a CUDA allocation fails, first close competing jobs on the 3080 and rerun. To lower peak memory in a fresh study, reduce `batch_size` and `eval_batch_size`, and increase `accum` proportionally to preserve the effective training batch size. Record changes and use the same settings across comparable arms. Exact floating-point reproducibility across different driver stacks is not guaranteed.

[PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) · [Qwen2 last-token logits](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/qwen2) · [PEFT adapter documentation](https://huggingface.co/docs/peft/v0.18.0/en/quicktour)
