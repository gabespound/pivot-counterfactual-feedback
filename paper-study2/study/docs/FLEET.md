# Measurement hosts

Run the top-level launcher from the desktop. The desktop measures the RTX 3080 via CUDA and owns policy training. The Ubuntu cluster hosts seven separate Vulkan servers, one per AMD card. The confirmation pass only remeasures AMD test targets. Finished cards can idle. Additional background work during measurement would change latency.

## Before starting

Keep the original PIVOT folder beside PIVOT2. If it lives elsewhere, set `PIVOT_PREVIOUS` to its project root. Use your existing working cluster login for `PIVOT_CLUSTER`. The coordinator uses SSH batch mode and an existing trusted host key. For example, if you set up a local SSH alias called `gpu-cluster`, check access from the desktop with

```bash
export PIVOT_CLUSTER=gpu-cluster
ssh -o BatchMode=yes "$PIVOT_CLUSTER" 'python3 --version && command -v vulkaninfo'
```

Use the verified `user@host` value from the launch instructions if the alias does not resolve. The runner does not require privileged access, mount anything, terminate existing model servers or change the installed system. Keep both machines awake. Use a persistent filesystem with space for measurements, model copies and temporary builds.

| Host | Expected devices | Runtime |
| --- | --- | --- |
| Desktop | One NVIDIA GeForce RTX 3080 | Linux x86-64, Python 3.10+, OpenSSH client, nvidia-smi, CUDA-capable driver |
| Cluster | Three AMD Radeon RX 7900 XTX and four AMD Radeon VII | Linux x86-64, Python 3.10+, tar, gzip, amdgpu, Mesa RADV, Mesa device-select layer, vulkaninfo, access to PCI sysfs and all seven render nodes |

The desktop selects the exact RTX 3080 by UUID and disables Vulkan for the child process. Each cluster worker checks an isolated PCI address, memory, model, AMD vendor/device IDs, the RADV driver and the server device list. RADV's optional AMD name prefix is supported. Multiple workers identifying as Vulkan0 is expected after isolation. No worker can be assigned to an A100, 9070 XT or an arbitrary ordinal. The server must report full GPU layer offload.

## Setup and previous artifacts

The original benchmark GGUF and both original server binaries are eligible for copying. Only matching SHA-256 digests are accepted. The desktop's original `.local/workspace` token and the prior study's source prefix identify the cluster cache. Retrieval is local to each host. Neither old folder is modified. The new run never imports previous measurement rows. Small- and large-policy preparation is separate.

For a cache miss the program can build [llama.cpp at the study commit](https://github.com/ggml-org/llama.cpp/commit/171527522610996f5f0acf12334e185156ca8f44) and download the pinned [Qwen2.5-1.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/dd26da440ef0330c47919d1ecae0966d24022222/qwen2.5-1.5b-instruct-q4_k_m.gguf). The measurement weights are distinct from the full-precision policy checkpoints. The installer verifies the Git commit, build flags and weight digest. Regular reruns revalidate the artifact hashes.

Fresh builds require Git, CMake 3.22.1+, Make, a C++ compiler and outbound HTTPS. The desktop needs a compatible CUDA toolkit with nvcc. The cluster typically also needs Ubuntu's libvulkan-dev, glslc and spirv-headers packages. Set `PIVOT_JOBS` to limit parallel build jobs. If using custom storage, `PIVOT_DESKTOP_MODEL` and `PIVOT_CLUSTER_MODEL` can specify absolute paths on their respective hosts to the pinned GGUF. Override executables are accepted for the study only when their checksums exactly match the earlier study. Leave these variables unset for normal operation.

## Recovery

Percentages in parentheses show the fraction of the current configuration's request waves completed, including warm-up. Individual waves take different amounts of time. Each completed per-device configuration receives a digest before resume can reuse it. A failed cluster measurement asks sibling sweeps to stop at the next wave boundary. An interrupted configuration is measured again in full.

Rerun the same launcher from the same folder. Keep `.local/workspace`, the local run directory and the printed private remote project directory intact. Individual SSH transport failures are retried during remote polling and data transfer. After a longer outage, rerunning the launcher can reconnect to a detached cluster stage and recover completed work. An interrupted setup may require running the command again. Avoid launching a second copy on the same machines.

For a failure, inspect the reported `runs/<id>/_host/<role>/<stage>/` directory on the corresponding host. Cluster stages write `launcher.log` there. Compare the most recent per-device log with the last recorded status. A digest, inventory or source mismatch stops the run to avoid mixing conditions. Preserve the original files when investigating. If the environment has changed irreversibly, run in a separate clean project after the old workers have finished.
