# Selecting hardware and running PIVOT

Use the commands below from the repository root. The same options apply to both studies. In a standalone copy of Study 2, drop the `study2` prefix after `run.sh`.

## Discover and choose devices

```bash
bash run.sh devices
```

This command lists the local inventory and exits. It does not install software, open an SSH connection, or run a benchmark. IDs such as `gpu0` are assigned at runtime. A card listed for measurement still has to pass preflight before use.

| Variable | Selection |
|---|---|
| `PIVOT_GPUS` | Local measurement IDs, comma-separated. Defaults to the first device. Use `all` to opt in to every visible measurement device. |
| `PIVOT_TRANSFER_GPUS` | Optional subset of those local inventory IDs. These devices supply held-out measurements only. Leave empty for a single GPU. |
| `PIVOT_TRAIN_GPU` | One local PyTorch training device. Defaults to the first training-capable device in the measurement selection. May also be a different local device. |
| `PIVOT_TRAIN_GPUS` | Study 2 only. A list of training devices using one PyTorch backend. Use this in place of the singular setting. |
| `PIVOT_POLICY_PYTHON` | Python executable in a compatible external environment. Required for ROCm. |
| `PIVOT_TRAIN_DTYPE` | `auto`, `bf16`, or `fp32`. Auto prefers native BF16 and uses FP32 on devices without that capability. |

Measurement and training selectors accept inventory IDs, integer indices, full PCI addresses or CUDA UUIDs. Transfer selectors use inventory IDs or indices from their own host. The runtime respects CUDA visibility restrictions. Avoid changing masks or card order during a run. An invalid, repeated or ambiguous selector stops the run. At least one primary measurement device is required across all hosts.

For example, if the inventory contains two suitable devices, the following configuration collects measurements on both, holds the second out of the training cases, and runs the optimizer on the first.

```bash
export PIVOT_GPUS=0,1
export PIVOT_TRANSFER_GPUS=1
export PIVOT_TRAIN_GPU=0
bash run.sh study2 plan --gpus 2 --transfer 1
bash run.sh study2 setup
bash run.sh study2 study --tag transfer
```

For two primary devices with two compatible Study 2 trainers, use the following settings.

```bash
unset PIVOT_TRANSFER_GPUS PIVOT_TRAIN_GPU
export PIVOT_GPUS=0,1
export PIVOT_TRAIN_GPUS=0,1
bash run.sh study2 study --tag parallel
```

The training role determines where a fit runs. The measurement role determines which observations enter the dataset. A transfer device can run the optimizer without exposing its measurements to the training examples. More measurement devices increase the size of the experiment. To accelerate fits on a fixed measurement set, change only the training selection for a new run.

## Runtime requirements

- Use Linux, Bash and Python 3.10 or later. The offline demo and standard tests use the Python standard library. Some tests open temporary loopback sockets or require the optional ML packages.
- CUDA measurements need a compatible driver and `nvidia-smi`. Building the server also requires a CUDA toolkit with `nvcc`.
- Vulkan measurements need a Linux render device, Mesa single-device selection through `DRI_PRIME`, `vulkaninfo` with PCI information and render permissions. Building requires Vulkan headers, shader compiler tools and SPIR-V headers.
- At least one local device must run the policy through CUDA or ROCm PyTorch. The worker checks physical device identity and isolates one GPU per process. See [policy setup](POLICY.md). There is no automatic CPU training fallback.
- Automatic builds require Git, CMake, Make and a C++ compiler. First setup can download llama.cpp, the benchmark GGUF, training packages and policy checkpoints. Allow disk space for build trees, caches, saved fits and reports. `PIVOT_JOBS` controls compilation parallelism.
- Stop competing workloads on the selected GPUs before taking timings. Setup does not stop services or change drivers. The server must fully offload its layers and report a single matching device.

## Using your own binaries

Use `PIVOT_SERVER` for a compatible llama-server or `PIVOT_SERVER_CUDA` and `PIVOT_SERVER_VULKAN` for separate executables. Use absolute paths. A custom `PIVOT_MODEL` supplies a local GGUF. Use the pinned Qwen benchmark model for direct comparisons. An alternative must support the same tokenization and chat interface and changes the experiment. Every host must supply the same model digest.

The default build uses the revision recorded in `pivot/setup_host.py`. Set `PIVOT_CUDA_ARCHITECTURES` only to override CMake's CUDA build targets. `setup` provisions the selected study, while `doctor` checks existing files and device bindings. Study 2 also performs a disposable optimizer step and adapter reload on every trainer.

## Optional remote measurements

Leave `PIVOT_REMOTE` unset for local operation. To add a worker host, configure a trusted SSH alias with key-based access. The remote account needs Python, tar, gzip, a quiet shell and the measurement prerequisites above. The coordinator sends the Python worker modules to a private workspace, then sends the measurement plan and, for Study 1 votes, public prompts. Policy fitting stays local.

```bash
export PIVOT_REMOTE=your-ssh-alias
ssh -o BatchMode=yes "$PIVOT_REMOTE" 'python3 --version'
export PIVOT_REMOTE_GPUS=0
bash run.sh study2 setup
bash run.sh study2 study --tag remote
```

Remote options use the prefix `PIVOT_REMOTE_` followed by `GPUS`, `TRANSFER_GPUS`, `SERVER`, `SERVER_CUDA`, `SERVER_VULKAN`, `MODEL` or `CUDA_ARCHITECTURES`. Paths refer to that host. The same inventory index on different hosts is valid. The coordinator assigns unique study IDs and validates the hardware, server and measurement hashes. Use a distinct physical machine for the optional SSH worker.

## Recovery and output

Each project has independent `.local/`, `runs/` and `return/` directories. A run records its configuration and device layout. Keep them intact for recovery. Run the same command to reuse verified configurations and completed fits. An interrupted fit starts again. Changing a device, model or code requires a new tag. Old result bundles should be replayed using their own version of the code.

```bash
bash run.sh status study
bash run.sh study2 status
bash run.sh study2 replay
bash run.sh study2 verify return/PIVOT2-study2-results.zip
```

Relative paths in launcher arguments are resolved from that study's project root. For a tagged run, supply the full run name to status or replay, for example `bash run.sh study2 status study2-parallel`. Before publishing a result, inspect its manifest and generated files for any local details you do not wish to share.
