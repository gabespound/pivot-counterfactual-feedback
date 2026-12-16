# PIVOT host preparation

Use the top-level README to start a run. The commands here cover only the **inference engine and benchmark weights**. The desktop training environment is separate. Run host commands in the project root on the indicated machine. Keep each machine's `.local/` private and separate.

## What the installer does

- Builds a single-backend `llama-server` inside the project. The AMD cluster gets Vulkan with RADV, and the desktop gets CUDA targeting compute capability 8.6. PIVOT does not require ROCm.
- Downloads one copy of the roughly 1.12 GB benchmark GGUF per host. All seven AMD workers share their host's model file.
- Checks pinned source and weight identities, then atomically records local paths, hashes and build metadata in `.local/host.json`. An interrupted HTTP transfer can resume from `.part` on a rerun. Interrupted builds reuse their CMake tree.
- Leaves existing model services, drivers and system packages alone. Setup does not launch the server or select a GPU. The runner separately verifies the allowlist before measurements.

Use Python 3.10+ on x86-64 Linux. First-time source setup needs HTTPS access to GitHub and Hugging Face, including the large-file CDN used by Hugging Face. It needs no API key. Use an unpacked project directory on a persistent filesystem with ample free space for the checkout, compiled objects, models and run data. Avoid a small tmpfs for builds.

## GPU cluster, Ubuntu

Use the account that will run the workers. It needs access to all seven AMD render nodes, the `amdgpu` driver and PCI sysfs. You need the 64-bit Mesa RADV driver, Mesa's device-select layer and `vulkaninfo`. Ubuntu's `mesa-vulkan-drivers` package normally provides both the ICD and the layer. A recent Mesa build must support selecting one physical card by PCI address even for identical cards.

For Ubuntu 24.04, typical package prerequisites are shown below. These package commands are optional administrative steps for missing dependencies. PIVOT never runs them. On older distributions, use a current Vulkan SDK and Mesa stack if the distribution toolchain is too old. Some packages are in Ubuntu's Universe repository.

```bash
sudo apt-get install python3 ca-certificates git build-essential cmake libvulkan-dev glslc spirv-headers mesa-vulkan-drivers vulkan-tools
```

The source build needs CMake 3.22.1 or newer. If a Vulkan SDK supplies `glslc`, ensure the program is available in the account's noninteractive SSH environment as well.

```bash
command -v vulkaninfo
command -v glslc
ls -l /dev/dri/renderD*
ls /usr/share/vulkan/implicit_layer.d/VkLayer_MESA_device_select.json
python3 -m pivot.setup_host --role cluster --jobs 8
```

The benchmark expects three RX 7900 XTX cards and four Radeon VII cards. A worker's `Vulkan0` means its one isolated PCI device. Duplicated ordinal labels are expected across processes. Do not hard-code seven Vulkan ordinals or override the per-worker device masks.

## Desktop, CachyOS or Arch

Use an existing working NVIDIA driver with `nvidia-smi`. For local compilation, install a compatible CUDA toolkit, host C++ compiler, CMake, Make and Git. Package names are `python`, `ca-certificates`, `base-devel`, `git`, `cmake`, `cuda` and `nvidia-utils`. Keep the NVIDIA userspace libraries matched to the installed driver. The installer looks for `nvcc` on PATH, then under `/opt/cuda/bin` and `/usr/local/cuda/bin`.

```bash
command -v nvidia-smi
python3 -m pivot.setup_host --role desktop --jobs 4
```

If NVCC rejects the system compiler, select a supported host compiler with `CUDAHOSTCXX` before the first configure, or supply a CUDA-only prebuilt executable. To recover from a cached failed configuration, move the affected `.local/build-v1.1.0-desktop` directory aside and rerun with the compatible toolchain. Reduce `--jobs` if compilation exhausts system RAM.

The desktop runner checks for exactly one RTX 3080 and binds it by NVIDIA UUID. CUDA compilation uses an explicit architecture. Neither the RX 9070 XT nor an A100 has a worker role.

## Existing servers and offline setup

Use a trusted executable from the same llama.cpp release, with its shared libraries available. Supply a CUDA-only build on the desktop and a Vulkan-only build on the cluster. A prebuilt executable skips compilation. Supplying both paths keeps this host preparation step offline.

```bash
python3 -m pivot.setup_host --role cluster --server /absolute/path/to/vulkan/llama-server --model /absolute/path/to/model.gguf
python3 -m pivot.setup_host --role desktop --server /absolute/path/to/cuda/llama-server --model /absolute/path/to/model.gguf
```

Run only the line for the appropriate host, replacing the example paths. `--skip-build` reuses a saved server or looks for `llama-server` on PATH. Do not pass a server URL. PIVOT starts private loopback instances with different configurations. These builds need `--list-devices`, `--device`, `--fit`, `--flash-attn on|off`, `--no-cache-prompt`, `--cache-ram`, `--no-webui` and the native `/completion` API.

Both hosts must use identical weights. Passing `--model` explicitly accepts a local GGUF after header and digest checks. Use the pinned weights for comparability, because a different tokenizer, context window or architecture can change the experiment. The installer cannot establish source provenance for prebuilt binaries. It records their SHA-256 values and leaves the source commit unset. Save the matching release information separately.

On rerun, cached overrides are reused and hashes rechecked. A changed cached binary or model fails validation. To switch artifacts intentionally, specify the new absolute paths and start a fresh study. If the cache path itself has a bad digest, move that file aside before retrying.

## Upstream pins

- [llama.cpp v1.1.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.0), [commit 171527522610996f5f0acf12334e185156ca8f44](https://github.com/ggml-org/llama.cpp/commit/171527522610996f5f0acf12334e185156ca8f44). See the [build guide](https://github.com/ggml-org/llama.cpp/blob/v1.1.0/docs/build.md) and [server documentation](https://github.com/ggml-org/llama.cpp/blob/v1.1.0/tools/server/README.md).
- [Qwen2.5-1.5B-Instruct, Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/dd26da440ef0330c47919d1ecae0966d24022222/qwen2.5-1.5b-instruct-q4_k_m.gguf), [upload revision dd26da440ef0330c47919d1ecae0966d24022222](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/commit/dd26da440ef0330c47919d1ecae0966d24022222). Expected file SHA-256 is `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`. This is the file digest, distinct from the Xet pointer hash.
- [Mesa DRI_PRIME semantics](https://docs.mesa3d.org/envvars.html#envvar-DRI_PRIME), [Mesa package files on Ubuntu](https://packages.ubuntu.com/noble/amd64/mesa-vulkan-drivers/filelist) and [CUDA toolkit files on Arch](https://archlinux.org/packages/extra/x86_64/cuda/files/).

The project archive excludes third-party source, binaries and weights. Their upstream licenses apply when downloaded.
