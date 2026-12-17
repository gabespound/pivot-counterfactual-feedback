"""Linux GPU inventory and private child bindings for serving and policy training.

Worker IDs are study labels. Only PCI identity and runtime UUIDs bind hardware.
No model list, topology, memory size or device count is assumed.
"""

from __future__ import annotations

import csv
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_SYS_PCI = Path("/sys/bus/pci/devices")
_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")
_UUID = re.compile(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.I)
_ROOT = Path(__file__).resolve().parents[1]
_MASKS = {"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
          "GPU_DEVICE_ORDINAL"}


def _output(argv, env):
    try:
        run = subprocess.run(
            argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL, env=env, timeout=90,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"GPU check could not run {argv[0]}: {exc}") from exc
    if run.returncode:
        detail = (run.stderr or run.stdout).strip()[-600:]
        raise RuntimeError(f"GPU check failed ({argv[0]}, {run.returncode}): {detail}")
    return run.stdout


def _pci(value):
    # NVML sometimes supplies an eight-digit PCI domain.
    value = re.sub(r"^0000(?=[0-9a-f]{4}:)", "", value.lower())
    if not _BDF.fullmatch(value):
        raise RuntimeError(f"Invalid GPU PCI address {value!r}")
    return value


def _cuda():
    mask = os.getenv("CUDA_VISIBLE_DEVICES")
    if mask is not None and mask.strip() in ("", "-1"):
        return []
    if not shutil.which("nvidia-smi"):
        return []
    raw = _output([
        "nvidia-smi", "--query-gpu=index,pci.bus_id,uuid,name,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ], dict(os.environ, LC_ALL="C"))
    cards = []
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 6:
            raise RuntimeError("Unexpected nvidia-smi inventory format")
        index, bus, uuid, name, mem, version = (x.strip() for x in row)
        if (not index.isdecimal() or not _UUID.fullmatch(uuid) or not name
                or (not mem.isdecimal() and mem not in ("[N/A]", "N/A"))):
            raise RuntimeError("Invalid index, UUID, name or memory in nvidia-smi inventory")
        cards.append(dict(backend="cuda", training_backend="cuda", cuda_index=index,
                          bdf=_pci(bus), uuid=uuid, name=name,
                          vram_mib=int(mem) if mem.isdecimal() else None,
                          driver=version))
    for key in ("uuid", "cuda_index", "bdf"):
        if len({g[key].lower() for g in cards}) != len(cards):
            raise RuntimeError(f"Duplicate {key} in CUDA inventory")
    if mask is None:
        return cards
    # nvidia-smi ignores CUDA_VISIBLE_DEVICES. Restrict the inventory before
    # converting user-facing IDs into the UUID passed to a child.
    selected = []
    for item in mask.lower().split(","):
        item = item.strip()
        if item == "-1":
            break
        matches = [g for g in cards if g["cuda_index"] == item or
                   (item.startswith("gpu-") and g["uuid"].lower().startswith(item))]
        if len(matches) != 1 or matches[0] in selected:
            raise RuntimeError(f"Invalid or ambiguous CUDA_VISIBLE_DEVICES entry {item!r}")
        selected.append(matches[0])
    return selected


def _vulkan():
    # sysfs permits listing candidates even before vulkan-tools is installed.
    cards = []
    for node in sorted(_SYS_PCI.glob("*:*:*.*")):
        if not _BDF.fullmatch(node.name) or not (node / "driver").is_symlink():
            continue
        driver = (node / "driver").resolve().name
        if driver == "nvidia" or not any((node / "drm").glob("renderD*")):
            continue
        try:
            vendor = int((node / "vendor").read_text().strip(), 16)
            device = int((node / "device").read_text().strip(), 16)
            memory = node / "mem_info_vram_total"
            mib = int(memory.read_text()) // (1024**2) if memory.is_file() else None
            product = node / "product_name"
            name = product.read_text().strip() if product.is_file() else ""
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"Cannot read the render device at {node.name}: {exc}") from exc
        cards.append(dict(backend="vulkan", training_backend="rocm" if driver == "amdgpu" else None,
                          bdf=node.name, driver=driver, vendor_id=vendor, device_id=device,
                          name=name or f"{driver} {vendor:04x}:{device:04x}", vram_mib=mib))
    return cards


def inventory():
    """All visible CUDA cards followed by other PCI render devices in PCI order."""
    cards = _cuda() + _vulkan()
    if len({g["bdf"] for g in cards}) != len(cards):
        raise RuntimeError("A physical GPU was enumerated more than once")
    for i, g in enumerate(cards):
        g["id"] = f"gpu{i}"
        g["family"] = re.sub("[^a-z0-9]+", "-", g["name"].lower()).strip("-")[:48] or g["backend"]
    return cards


def _select(cards, value):
    if not cards:
        raise RuntimeError("No visible GPUs. Check drivers, render access and device visibility.")
    if value is None:
        return cards[:1]
    if value.strip().lower() == "all":
        return cards[:]
    result = []
    for item in value.split(","):
        item = item.strip().lower()
        if item.isdecimal():
            item = "gpu" + item
        matches = [g for g in cards if item and item in (
            g["id"], g["bdf"], g.get("uuid", "").lower()
        )]
        if len(matches) != 1:
            raise RuntimeError(f"Unknown or ambiguous GPU selector {item!r}. Check the host inventory.")
        if matches[0] in result:
            raise RuntimeError("A GPU was selected more than once")
        result.append(matches[0])
    return result


def discover(role=None):
    """Select local measurement GPUs. A host role never implies a particular GPU."""
    return _select(inventory(), os.getenv("PIVOT_GPUS"))


def trainers():
    """Selected fit devices must use one compatible PyTorch build."""
    one = os.getenv("PIVOT_TRAIN_GPU")
    many = os.getenv("PIVOT_TRAIN_GPUS")
    if one is not None and many is not None:
        raise RuntimeError("Use either PIVOT_TRAIN_GPU or PIVOT_TRAIN_GPUS, not both")
    if one is not None:
        selected = _select(inventory(), one)
        if len(selected) != 1:
            raise RuntimeError("PIVOT_TRAIN_GPU must select exactly one device")
    elif many is not None:
        selected = _select(inventory(), many)
        if many.strip().lower() == "all":
            selected = [g for g in selected if g["training_backend"]]
    else:
        selected = [g for g in discover() if g["training_backend"]][:1]
    if not selected or any(not g["training_backend"] for g in selected):
        raise RuntimeError("Select a local CUDA or ROCm training device")
    if len({g["training_backend"] for g in selected}) != 1:
        raise RuntimeError("All policy training GPUs must use the same backend")
    return selected


def trainer():
    return trainers()[0]


def _hip_addresses():
    """Query the HIP library already loaded by the selected PyTorch build."""
    libs = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and re.fullmatch(
            r"libamdhip64[^/]*\.so(?:\.[0-9]+)*", Path(fields[-1]).name
        ):
            libs.add(fields[-1])
    if len(libs) != 1:
        raise RuntimeError("Expected exactly one loaded PyTorch HIP runtime")
    lib = ctypes.CDLL(libs.pop())
    count = ctypes.c_int()
    if lib.hipGetDeviceCount(ctypes.byref(count)) or count.value < 1:
        raise RuntimeError("No HIP devices available. Check render and /dev/kfd permissions.")
    addresses = []
    for i in range(count.value):
        buf = ctypes.create_string_buffer(64)
        if lib.hipDeviceGetPCIBusId(buf, len(buf), i):
            raise RuntimeError("Cannot read HIP device PCI address")
        addresses.append(_pci(buf.value.decode("ascii")))
    return addresses


def _rocm_mask(python, bdf, env):
    """Resolve a PCI address in the actual training wheel before starting a fit."""
    if python is None:
        candidate = _ROOT / ".local/venv/bin/python"
        python = candidate if candidate.is_file() else sys.executable
    # Preserve inherited visibility during discovery. Narrow it to one token
    # for the child and independently check the resulting physical device.
    masks = [os.environ[k] for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES",
                                     "GPU_DEVICE_ORDINAL") if k in os.environ]
    if len(masks) > 1:
        raise RuntimeError("Conflicting ROCm visibility masks. Use ROCR_VISIBLE_DEVICES alone.")
    probe = dict(env)
    if masks:
        tokens = [s.strip() for s in masks[0].split(",")]
        if not all(re.fullmatch(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+)", t) for t in tokens):
            raise RuntimeError("No valid ROCm devices in the inherited visibility mask")
        probe["ROCR_VISIBLE_DEVICES"] = ",".join(tokens)
    script = (
        "import torch, json, sys; sys.path.insert(0,sys.argv[1]); "
        "from pivot.hardware import _hip_addresses; print(json.dumps(_hip_addresses()))"
    )
    raw = _output([str(python), "-I", "-B", "-c", script, str(_ROOT)], probe)
    try:
        addresses = json.loads(raw.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError("Cannot read the ROCm runtime inventory") from exc
    if not isinstance(addresses, list) or addresses.count(bdf) != 1 or (
        masks and len(tokens) != len(addresses)
    ):
        raise RuntimeError("Selected GPU is missing or ambiguous in the ROCm runtime")
    ordinal = addresses.index(bdf)
    return tokens[ordinal] if masks else str(ordinal)


def gpu_env(gpu, training=False, python=None):
    """Isolate one physical GPU without mutating the parent or sibling workers."""
    bdf = _pci(gpu["bdf"])
    backend = gpu.get("training_backend") if training else gpu.get("backend")
    remove = ("GGML_", "LLAMA_ARG_", "LLAMA_LOG_", "MESA_", "DRI_PRIME",
              "RADV_", "CUDA_MPS_", "HSA_OVERRIDE_", "VK_")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(remove) and k not in _MASKS
           and k not in {"NODEVICE_SELECT", "MTMD_BACKEND_DEVICE", "LD_PRELOAD"}}
    env["LC_ALL"] = "C"
    if training:
        env.update(PIVOT_TRAIN_BACKEND=backend, PIVOT_TRAIN_BDF=bdf)
    if backend == "cuda":
        if not _UUID.fullmatch(gpu.get("uuid", "")):
            raise RuntimeError("A complete CUDA UUID is required")
        env.update(CUDA_VISIBLE_DEVICES=gpu["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   VK_DRIVER_FILES="/dev/null", VK_ICD_FILENAMES="/dev/null")
    elif training and backend == "rocm":
        env["ROCR_VISIBLE_DEVICES"] = _rocm_mask(python, bdf, env)
    elif not training and backend == "vulkan":
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        for key in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
            if key in os.environ:
                env[key] = os.environ[key]
        env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1",
                   ROCR_VISIBLE_DEVICES="-1", DRI_PRIME="pci-" + re.sub(r"[:.]", "_", bdf) + "!")
    else:
        raise RuntimeError("Unsupported GPU backend for this operation")
    return env


def check_training_device(torch):
    """Called in the isolated PyTorch worker before loading any model."""
    kind = os.environ.get("PIVOT_TRAIN_BACKEND")
    expected = _pci(os.getenv("PIVOT_TRAIN_BDF", ""))
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("The training process must see exactly one device")
    if kind == "rocm" and getattr(torch.version, "hip", None):
        addresses = _hip_addresses()
        if len(addresses) != 1:
            raise RuntimeError("HIP must expose exactly one physical GPU")
        actual = addresses[0]
    elif kind == "cuda" and getattr(torch.version, "cuda", None):
        expected_uuid = os.getenv("CUDA_VISIBLE_DEVICES", "")
        if not _UUID.fullmatch(expected_uuid):
            raise RuntimeError("The CUDA training UUID is missing or invalid")
        uuid = getattr(torch.cuda.get_device_properties(0), "uuid", None)
        if uuid is not None and str(uuid).lower().removeprefix("gpu-") != expected_uuid[4:].lower():
            raise RuntimeError("PyTorch UUID does not match the selected CUDA GPU")
        # Also works with versions of PyTorch that do not publish device UUIDs.
        lib = ctypes.CDLL("libcuda.so.1")
        buf = ctypes.create_string_buffer(64)
        device = ctypes.c_int()
        if (lib.cuInit(0) or lib.cuDeviceGet(ctypes.byref(device), 0)
                or lib.cuDeviceGetPCIBusId(buf, len(buf), device)):
            raise RuntimeError("Cannot obtain the CUDA training PCI address")
        actual = _pci(buf.value.decode("ascii"))
    else:
        raise RuntimeError("The selected training GPU and PyTorch build do not match")
    if actual != expected:
        raise RuntimeError(f"Training GPU at {actual} does not match selected PCI address {expected}")


def _vulkan_identity(gpu, raw):
    """Reject software devices, extra GPUs and wrong PCI selection."""
    def field(key):
        found = re.findall(rf"(?m)^[ \t]*{key}[ \t]*=[ \t]*(.+?)[ \t]*$", raw)
        if len(found) != 1:
            raise RuntimeError(f"Expected one Vulkan {key}. Check DRI_PRIME and the Vulkan ICD.")
        return found[0]

    def number(key):
        value = field(key)
        try:
            return int(value, 16 if value.lower().startswith("0x") else 10)
        except ValueError as exc:
            raise RuntimeError(f"Invalid Vulkan {key}") from exc

    bdf = (f"{number('pciDomain'):04x}:{number('pciBus'):02x}:"
           f"{number('pciDevice'):02x}.{number('pciFunction')}")
    if (bdf != gpu["bdf"] or number("vendorID") != gpu["vendor_id"]
            or number("deviceID") != gpu["device_id"]):
        raise RuntimeError("Vulkan PCI identity differs from selected GPU")
    return field("deviceName"), field("driverVersion")


def verify(gpu, server):
    """Recheck physical identity and the supplied llama-server's device list."""
    keys = ("bdf", "vendor_id", "device_id", "uuid", "backend", "name")
    if not any(all(g.get(k) == gpu.get(k) for k in keys) for g in discover()):
        raise RuntimeError("GPU selection changed. Rerun discovery.")
    env = gpu_env(gpu)
    if gpu["backend"] == "vulkan":
        expected = "Vulkan0"
        name, version = _vulkan_identity(gpu, _output(["vulkaninfo"], env))
        gpu["driver_version"] = version
        gpu["device_name"] = name
    else:
        expected, name = "CUDA0", gpu["name"]
    raw = _output([str(server), "--list-devices"], env)
    sections = re.split(r"(?m)^[ \t]*Available devices:[ \t]*$", raw)
    devices = [line.strip() for line in sections[-1].splitlines() if line.strip()]
    if len(sections) != 2 or len(devices) != 1:
        raise RuntimeError(f"Expected one isolated {expected} in the server's device list")
    label, sep, desc = devices[0].partition(":")
    # Server output appends memory totals in parentheses.
    model = re.sub(r"\s+\([^()]*\b(?:MiB|GiB)\b[^()]*\)$", "", desc.strip())
    if not sep or label.strip() != expected or model.casefold() != name.casefold():
        raise RuntimeError(f"Expected {expected} {name}, got {devices[0]}")
    return expected
