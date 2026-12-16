"""Fail-closed, per-child GPU selection on the two PIVOT nodes (Linux x86-64).

The 7 AMD workers have identical public ordinals after isolation. Validate the
*physical* PCI address using vulkaninfo as well as the actual server's inventory.
See https://docs.mesa3d.org/envvars.html (DRI_PRIME) and
https://docs.nvidia.com/deploy/topics/topic_5_2_1.html (CUDA_VISIBLE_DEVICES).
"""

from __future__ import annotations

import csv
import os
import re
import subprocess
from pathlib import Path

_SYS_PCI = Path("/sys/bus/pci/devices")
_ICDS = [
    Path(base) / f"vulkan/icd.d/{name}"
    for base in ("/usr/share", "/etc", "/usr/local/share")
    for name in ("radeon_icd.x86_64.json", "radeon_icd.json")
]
_AMD = {
    # 744c is shared with smaller Navi 31 cards. Also require VRAM and model name.
    "xtx": ("744c", 24, 3, "AMD Radeon RX 7900 XTX"),
    "vii": ("66af", 16, 4, "AMD Radeon VII"),
}
_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]")
_UUID = re.compile(r"GPU-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", re.I)
_RTX = re.compile(r"(?:NVIDIA )?GeForce RTX 3080", re.I)


def _output(argv: list[str], env: dict[str, str]) -> str:
    try:
        run = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            env=env,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"GPU check could not run {argv[0]}: {exc}") from exc
    if run.returncode:
        detail = (run.stderr or run.stdout).strip()[-600:]
        raise RuntimeError(f"GPU check failed ({argv[0]}, {run.returncode}): {detail}")
    return run.stdout


def _cluster() -> list[dict]:
    found = []
    for family, (device, gib, count, name) in _AMD.items():
        devices = []
        for node in sorted(_SYS_PCI.glob("*:*:*.*")):
            if not _BDF.fullmatch(node.name):
                continue
            if (node / "vendor").read_text().strip().lower() != "0x1002":
                continue
            if (node / "device").read_text().strip().lower() != "0x" + device:
                continue
            if (node / "driver").resolve().name != "amdgpu":
                raise RuntimeError(f"{node.name}: expected amdgpu driver")
            mib = int((node / "mem_info_vram_total").read_text().strip()) // (1024**2)
            if not gib * 1024 - 1024 <= mib <= gib * 1024 + 128:
                raise RuntimeError(f"{node.name} has {mib} MiB, expected {gib} GiB {name}")
            devices.append(
                dict(
                    id=f"{family}{len(devices) + 1}",
                    family=family,
                    name=name,
                    bdf=node.name,
                    device_id=device,
                    vram_mib=mib,
                )
            )
        if len(devices) != count:
            raise RuntimeError(f"cluster requires exactly {count} x {name}, found {len(devices)}")
        found.extend(devices)
    return found


def _desktop() -> list[dict]:
    raw = _output(
        [
            "nvidia-smi",
            "--query-gpu=pci.bus_id,uuid,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        dict(os.environ, LC_ALL="C"),
    )
    cards = []
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 5:
            raise RuntimeError("Unexpected nvidia-smi inventory format")
        bus, uuid, name, memory, version = (v.strip() for v in row)
        if not _RTX.fullmatch(name):
            continue
        # NVML uses an 8-hex-digit domain, sysfs uses 4.
        bdf = re.sub(r"^0000(?=[0-9a-f]{4}:)", "", bus.lower())
        if not _BDF.fullmatch(bdf) or not _UUID.fullmatch(uuid):
            raise RuntimeError("RTX 3080 has an invalid PCI address or GPU UUID")
        cards.append(
            dict(
                id="rtx3080",
                family="rtx3080",
                name=name,
                bdf=bdf,
                uuid=uuid,
                vram_mib=int(memory),
                driver="NVIDIA " + version,
            )
        )
    if len(cards) != 1:
        raise RuntimeError(f"desktop requires exactly one GeForce RTX 3080, found {len(cards)}")
    return cards


def discover(role: str) -> list[dict]:
    """Return fresh allowlisted devices, ordered by family then PCI slot."""
    if role not in ("cluster", "desktop"):
        raise ValueError("role must be cluster or desktop")
    try:
        return _cluster() if role == "cluster" else _desktop()
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Invalid {role} GPU inventory: {exc}") from exc


def gpu_env(gpu: dict) -> dict[str, str]:
    """Get a dedicated child environment. Never mutate the parent across threads."""
    family, bdf = gpu.get("family"), gpu.get("bdf", "")
    if not _BDF.fullmatch(bdf):
        raise RuntimeError("Invalid GPU PCI address")
    # Avoid inherited masks, game overlays, and launcher defaults invalidating
    # the independently checked binding. No global export, no driver changes.
    remove = ("VK_", "GGML_", "LLAMA_ARG_", "LLAMA_LOG_", "MESA_", "DRI_PRIME", "RADV_", "CUDA_MPS_")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(remove)
        and k not in {"NODEVICE_SELECT", "MTMD_BACKEND_DEVICE", "LD_PRELOAD"}
    }
    env.update(
        LC_ALL="C",
        HIP_VISIBLE_DEVICES="-1",
        ROCR_VISIBLE_DEVICES="-1",
        GPU_DEVICE_ORDINAL="-1",
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
    )
    if family == "rtx3080":
        if not (
            _UUID.fullmatch(gpu.get("uuid", ""))
            and _RTX.fullmatch(gpu.get("name", ""))
            and gpu.get("id") == "rtx3080"
        ):
            raise RuntimeError("Expected a discovered RTX 3080 and full UUID")
        # Also suppress any dynamically loaded Vulkan backend on this node.
        env.update(
            CUDA_VISIBLE_DEVICES=gpu["uuid"], VK_DRIVER_FILES="/dev/null", VK_ICD_FILENAMES="/dev/null"
        )
    elif family in _AMD and gpu.get("device_id") == _AMD[family][0]:
        # Do not initialize presentation surfaces on an SSH-forwarded display.
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        icd = next((str(p) for p in _ICDS if p.is_file()), None)
        if not icd:
            raise RuntimeError("Missing RADV ICD. Install mesa-vulkan-drivers (64-bit).")
        prime = "pci-" + re.sub(r"[:.]", "_", bdf) + "!"
        env.update(
            CUDA_VISIBLE_DEVICES="-1", VK_DRIVER_FILES=icd, VK_ICD_FILENAMES=icd, DRI_PRIME=prime
        )
    else:
        raise RuntimeError("Refusing unrecognized or disallowed GPU")
    return env


def _model_ok(family: str, desc: str) -> bool:
    # The suffix after a model can contain driver, memory or PCI information.
    name = re.split(r"\s+\(", desc.strip(), maxsplit=1)[0]
    if family == "rtx3080":
        return bool(_RTX.fullmatch(name))
    return name.casefold().removeprefix("amd ") == _AMD[family][3].casefold().removeprefix("amd ")


def _check_vulkan(gpu: dict, raw: str) -> str:
    """Bind even identical GPUs by VK_EXT_pci_bus_info, not enumeration order."""

    def field(key: str) -> str:
        hits = re.findall(rf"(?m)^[ \t]*{key}[ \t]*=[ \t]*(.+?)\s*$", raw)
        if len(hits) != 1:
            raise RuntimeError(
                f"{gpu['id']}: vulkaninfo reported {len(hits)} {key} entries, expected 1. "
                "Check RADV, render permissions and Mesa device-select with DRI_PRIME=pci-...!"
            )
        return hits[0]

    def number(key: str) -> int:
        value = field(key)
        try:
            return int(value, 16 if value.lower().startswith("0x") else 10)
        except ValueError as exc:
            raise RuntimeError(f"Bad vulkaninfo {key}: {value}") from exc

    model = field("deviceName")
    if (
        not _model_ok(gpu["family"], model)
        or number("vendorID") != 0x1002
        or number("deviceID") != int(gpu["device_id"], 16)
        or not re.search(r"(?im)^\s*driverName\s*=\s*radv\s*$", raw)
    ):
        raise RuntimeError(f"{gpu['id']}: expected {gpu['name']} on RADV, found {model}")
    bdf = (
        f"{number('pciDomain'):04x}:{number('pciBus'):02x}:"
        f"{number('pciDevice'):02x}.{number('pciFunction')}"
    )
    if bdf != gpu["bdf"]:
        raise RuntimeError(f"{gpu['id']}: DRI_PRIME selected {bdf}, expected {gpu['bdf']}")
    driver = re.search(r"(?im)^[ \t]*driverInfo[ \t]*=[ \t]*(Mesa [\w.+~-]+)", raw)
    return "RADV " + (driver.group(1) if driver else field("driverVersion"))


def verify(gpu: dict, server: str) -> str:
    """Check a fresh inventory and *this executable* before handing out an ordinal.

    Records driver provenance on gpu. Always use gpu_env(gpu) and the returned
    explicit --device when launching.
    """
    role = "desktop" if gpu.get("family") == "rtx3080" else "cluster"
    if not any(all(gpu.get(k) == v for k, v in g.items()) for g in discover(role)):
        raise RuntimeError("GPU not in current allowlist, re-run discovery")
    env = gpu_env(gpu)
    driver = _check_vulkan(gpu, _output(["vulkaninfo"], env)) if role == "cluster" else gpu["driver"]
    expected = "Vulkan0" if role == "cluster" else "CUDA0"
    raw = _output([server, "--list-devices"], env)
    sections = re.split(r"(?m)^\s*Available devices:\s*$", raw)
    devices = [line.strip() for line in sections[-1].splitlines() if line.strip()]
    if len(sections) != 2 or len(devices) != 1:
        raise RuntimeError(
            f"{gpu['id']}: require only {expected} in --list-devices. "
            f"Use a single-backend llama-server. Output: {raw[-350:]!r}"
        )
    label, sep, description = devices[0].partition(":")
    if not sep or label.strip() != expected or not _model_ok(gpu["family"], description):
        raise RuntimeError(f"{gpu['id']}: expected {expected} {gpu['name']}, found {devices[0]}")
    gpu["driver"] = driver
    return expected
