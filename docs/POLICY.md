# Policy training

PIVOT fits Qwen2.5-0.5B-Instruct on the first study. PIVOT2 also fits the 1.5B checkpoint. Both use the same six action letters. The quantized server that produces timing measurements is separate from the policy checkpoints.

## Choose a training environment

For automatic CUDA setup, install Python 3.11 or 3.12 with `venv` and `ensurepip`, or provide `uv`. The installer creates a private environment in that study's `.local/venv`. The pinned wheel uses CUDA 12.8. See `pivot/policy_setup.py` for all package versions and model digests.

For ROCm, or to use another compatible CUDA build, activate your own Python environment with a GPU-enabled PyTorch build. Install the matching policy packages there, then select its interpreter explicitly.

```bash
export PIVOT_POLICY_PYTHON="$(command -v python3)"
bash run.sh setup
bash run.sh doctor
```

The runner checks this external environment without installing into it. It requires Python 3.10+, PyTorch, Transformers with Qwen2 support, tokenizers, PEFT, accelerate, huggingface-hub, safetensors and NumPy. It verifies physical device binding and matrix multiplication before fitting. ROCm requires a supported HIP runtime and access to the render device and compute interface.

Use `PIVOT_POLICY_DIR` for a local copy of the small policy checkpoint. For Study 2, `PIVOT_POLICY_LARGE_DIR` supplies the larger checkpoint. Each source directory must contain the pinned config, tokenizer files and model weights. If using the Study 1 cache for Study 2, set `PIVOT_PREVIOUS` to the absolute Study 1 project path. Cache reuse is optional.

## Training and feedback

The policy uses LoRA updates on attention query and value projections. The DPO loss compares chosen and rejected action logits relative to a frozen reference. Study 1 also evaluates the unmodified checkpoint, a bandit learner and a critic trained from order-stable judgments when enough comparisons are available.

To add anonymous human preferences to Study 1 after the cases exist, run the following from the project root.

```bash
python3 -m pivot.labels runs/study --minutes 30
```

Finish labeling before the human arm starts. Eight or more decisive labels are required. Changing labels after training changes the experiment.

## Memory and reproducibility

Keep the selected GPUs idle except for the experiment. FP32 needs more memory than BF16. If a preflight runs out of memory, consider smaller adapter batches and adjust gradient accumulation to preserve the effective batch size. Use a new tag and report the change. In Study 2, the replication arm uses `configs/study.json` and the new comparisons use `configs/followup.json`.

The trainer records library versions, precision and device type. Matching seeds cannot guarantee identical results across platforms. Exact replay uses saved scores. Retain the local adapters separately for new evaluations.
