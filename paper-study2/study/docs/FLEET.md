# Measurement and training devices

Run `bash run.sh devices` from the study directory. The inventory assigns IDs to visible CUDA devices and Linux PCI render devices. The hardware test binds each process to one physical card and checks that llama-server sees the expected backend. The GPU model is discovered at run time.

## Local operation

- Set `PIVOT_GPUS` to one or more inventory IDs, for example `0` or `0,1`. The default is the first visible device. Use `all` to select the whole visible inventory. Full PCI addresses and CUDA UUIDs are also accepted.
- Set `PIVOT_TRANSFER_GPUS` to a subset of the selected inventory IDs to reserve their observations for transfer. Omit it for ordinary training and evaluation. Keep at least one primary device.
- Use `PIVOT_TRAIN_GPU` to select a particular local trainer. For parallel fits, use `PIVOT_TRAIN_GPUS` instead, with a comma-separated list of compatible cards on the same PyTorch backend. Read [the model setup guide](SCALE.md) before the first run.
- The offline plan uses explicit counts. Run `bash run.sh plan --gpus 2 --transfer 1` to estimate the work for one primary and one transfer device. A bare `plan` assumes one primary.

Use Linux, Bash and Python 3.10+. CUDA requires a driver and `nvidia-smi`. Mesa Vulkan requires render access, PCI information from `vulkaninfo` and working single-device selection with `DRI_PRIME`. Automatic builds use Git, CMake, Make, C++ tools and either CUDA development tools or Vulkan headers, shader tools and SPIR-V headers. `PIVOT_JOBS` controls parallel compilation.

To supply a trusted executable, set `PIVOT_SERVER` or a backend-specific `PIVOT_SERVER_CUDA` or `PIVOT_SERVER_VULKAN`. Set `PIVOT_MODEL` to a local GGUF for the measurement workload. Use absolute paths. The default is the pinned Qwen GGUF. Substituting another model changes the measurement task. Confirm the same digest across hosts.

## Optional SSH measurements

Set `PIVOT_REMOTE` to a trusted SSH alias or user and host with key-based access. The worker needs Python, tar, gzip, benchmark prerequisites and a quiet shell. Use `PIVOT_REMOTE_GPUS` and optionally `PIVOT_REMOTE_TRANSFER_GPUS` for the remote inventory. The remote paths `PIVOT_REMOTE_SERVER`, `PIVOT_REMOTE_SERVER_CUDA`, `PIVOT_REMOTE_SERVER_VULKAN` and `PIVOT_REMOTE_MODEL` refer to files there. Leave the remote setting unset for local runs.

The coordinator assigns unique study IDs across hosts. Matched workloads run in parallel across selected cards. The independent confirmation pass uses primary devices only. Measurements finish before policy fitting so the optimizer cannot disturb the timings. Policy training uses the local training selection.

## Recovery

Run the same command with the original selection to resume. Retain the study directory, the private local cache and the optional remote workspace. The launcher verifies software, device assignments and measurements before reusing completed work. Look under `runs/<run>/_host/<role>/<stage>/` for local progress logs. Keep a copy of any partial run before changing software or device settings. Start changed experiments with a fresh tag.
