"""Offline regression tests for GPU isolation. Never call local GPU tools."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pivot import hardware as hw

_UUID = "GPU-4ec67be2-abcd-1234-ba23-12aaafdb1234"
_RTX = f"00000000:0F:00.0, {_UUID}, NVIDIA GeForce RTX 3080, 10240, 580.10.15\n"
_A100 = "00000000:01:00.0, GPU-00000000-0000-0000-0000-000000000000, NVIDIA A100, 81920, 580.10.15\n"
_CUDA = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3080 (10240 MiB, 8500 MiB free)\n"


def _pci(root: Path, bus: int, dev: str, gib: int) -> Path:
    node = root / f"0000:{bus:02x}:00.0"
    node.mkdir()
    (node / "vendor").write_text("0x1002\n")
    (node / "device").write_text(f"0x{dev}\n")
    (node / "mem_info_vram_total").write_text(str((gib * 1024 - 16) * 1024**2))
    (node / "driver").symlink_to(root / "amdgpu")
    return node


def _vk(gpu: dict, bus=None):
    if bus is None:
        bus = int(gpu["bdf"][5:7], 16)
    gen = "VEGA20" if gpu["family"] == "vii" else "NAVI31"
    model = gpu["name"] + " (RADV " + gen + ")"
    raw = f"""GPU0:
VkPhysicalDeviceProperties:
   deviceName    = {model}
   vendorID      = 0x1002
   deviceID      = 0x{gpu["device_id"]}
VkPhysicalDevicePCIBusInfoPropertiesEXT:
   pciDomain = 0
   pciBus = {bus}
   pciDevice = 0
   pciFunction = 0
VkPhysicalDeviceDriverProperties:
   driverName = radv
   driverInfo = Mesa 26.0.6-arch1.1
"""
    return raw, f"Available devices:\n  Vulkan0: {model} (16000 MiB, 15000 MiB free)\n"


class HardwareTests(unittest.TestCase):
    def setUp(self):
        tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(tempdir.cleanup)
        self.root = Path(tempdir.name)
        self.icd = self.root / "radeon_icd.x86_64.json"
        self.icd.touch()
        for name, value in (("_SYS_PCI", self.root), ("_ICDS", [self.icd])):
            p = patch.object(hw, name, value)
            p.start()
            self.addCleanup(p.stop)
        for bus in [192, 17, 51]:
            _pci(self.root, bus, "744c", 24)
        for bus in [1, 4, 221, 254]:
            _pci(self.root, bus, "66af", 16)
        _pci(self.root, 5, "7550", 16)  # 9070 XT must never be assigned

    def test_seven_distinct_workers(self):
        cards = hw.discover("cluster")
        self.assertEqual([c["id"] for c in cards], "xtx1 xtx2 xtx3 vii1 vii2 vii3 vii4".split())
        self.assertEqual(len({c["bdf"] for c in cards}), 7)
        self.assertNotIn("0000:05:00.0", [c["bdf"] for c in cards])
        self.assertEqual(cards[2]["bdf"], "0000:c0:00.0")
        prime = set()
        with patch.dict(
            os.environ,
            {
                "VK_LOADER_LAYERS_DISABLE": "*",
                "DRI_PRIME": "1",
                "MESA_VK_DEVICE_SELECT": "1002:7550",
                "GGML_VK_VISIBLE_DEVICES": "3",
                "LLAMA_ARG_DEVICE": "Vulkan6",
            },
        ):
            for card in cards:
                with patch.object(hw, "_output", side_effect=_vk(card)) as calls:
                    self.assertEqual(hw.verify(card, "/opt/llama-server"), "Vulkan0")
                    self.assertEqual(card["driver"], "RADV Mesa 26.0.6-arch1.1")
                    first, second = calls.call_args_list
                    self.assertEqual(first.args[0], ["vulkaninfo"])
                    self.assertEqual(second.args[0], ["/opt/llama-server", "--list-devices"])
                    env = hw.gpu_env(card)
                    self.assertEqual(first.args[1], env)
                    self.assertEqual(second.args[1], env)
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
                    self.assertEqual(env["VK_ICD_FILENAMES"], str(self.icd))
                    self.assertEqual(env["VK_DRIVER_FILES"], str(self.icd))
                    for key in (
                        "GGML_VK_VISIBLE_DEVICES",
                        "MESA_VK_DEVICE_SELECT",
                        "LLAMA_ARG_DEVICE",
                        "VK_LOADER_LAYERS_DISABLE",
                    ):
                        self.assertNotIn(key, env)
                    prime.add(env["DRI_PRIME"])
            self.assertEqual(os.environ["DRI_PRIME"], "1")
        self.assertEqual(len(prime), 7)
        self.assertIn("pci-0000_c0_00_0!", prime)

    def test_optional_vendor_prefix_in_vulkan_and_llama_inventory(self):
        for card in hw.discover("cluster"):
            vk, inventory = _vk(card)
            for prefix_vk in ("AMD ", ""):
                for prefix_server in ("AMD ", ""):
                    probe = vk.replace("AMD Radeon", prefix_vk + "Radeon")
                    listing = inventory.replace("AMD Radeon", prefix_server + "Radeon")
                    with self.subTest(gpu=card["id"], vulkan=prefix_vk, server=prefix_server):
                        with patch.object(hw, "_output", side_effect=[probe, listing]):
                            self.assertEqual(hw.verify(dict(card), "llama-server"), "Vulkan0")

    def test_unprefixed_radv_still_requires_exact_device_and_bus(self):
        card = hw.discover("cluster")[0]
        vk, inventory = [s.replace("AMD Radeon", "Radeon") for s in _vk(card)]
        self.assertIn("Radeon RX 7900 XTX (RADV NAVI31)", vk)
        for bad in [
            vk.replace("7900 XTX", "7900 XT"),
            vk.replace("7900 XTX", "9070 XT"),
            vk.replace("0x1002", "0x10de"),
            vk.replace("0x744c", "0x7550"),
            vk.replace("driverName = radv", "driverName = amdvlk"),
            vk.replace("pciBus = 17", "pciBus = 51"),
            vk + vk,
        ]:
            with patch.object(hw, "_output", side_effect=[bad, inventory]):
                with self.assertRaises(RuntimeError):
                    hw.verify(dict(card), "llama-server")
        for wrong in ("7900 XT", "9070 XT", "7900 XTX extra"):
            with patch.object(hw, "_output", side_effect=[vk, inventory.replace("7900 XTX", wrong)]):
                with self.assertRaises(RuntimeError):
                    hw.verify(dict(card), "llama-server")
        self.assertFalse(hw._model_ok("vii", "Radeon VIII (RADV VEGA20)"))
        self.assertFalse(hw._model_ok("xtx", "AMD AMD Radeon RX 7900 XTX (RADV NAVI31)"))

    def test_missing_or_extra_target_fails(self):
        _pci(self.root, 8, "744c", 24)
        with self.assertRaisesRegex(RuntimeError, "exactly 3"):
            hw.discover("cluster")
        (self.root / "0000:08:00.0" / "device").write_text("0x0001")
        (self.root / "0000:fe:00.0" / "device").write_text("0x0001")
        with self.assertRaisesRegex(RuntimeError, "exactly 4"):
            hw.discover("cluster")

    def test_navi31_xt_not_xtx(self):
        (self.root / "0000:c0:00.0" / "mem_info_vram_total").write_text(str(20 * 1024**3))
        with self.assertRaisesRegex(RuntimeError, "24 GiB"):
            hw.discover("cluster")

    def test_ambiguous_vulkan_never_falls_back_to_ordinal(self):
        card = hw.discover("cluster")[0]
        vk, inventory = _vk(card)
        for bad in [
            vk + vk,
            _vk(card, 51)[0],
            vk.replace("XTX", "XT"),
            vk.replace("pciBus", "UNKNOWN"),
            vk.replace("radv", "amdvlk"),
            vk.replace("0x744c", "0x7550"),
        ]:
            with patch.object(hw, "_output", return_value=bad) as calls:
                with self.assertRaises(RuntimeError):
                    hw.verify(card, "llama-server")
                self.assertEqual(calls.call_count, 1)
        for bad in [
            inventory + " Vulkan1: AMD Radeon VII\n",
            inventory.replace("XTX", "XT"),
            inventory.replace("Vulkan0", "Vulkan1"),
            "(none)",
            _CUDA,
        ]:
            with patch.object(hw, "_output", side_effect=[vk, bad]):
                with self.assertRaises(RuntimeError):
                    hw.verify(card, "llama-server")

    def test_disallowed_or_stale_gpu(self):
        with self.assertRaises(ValueError):
            hw.discover("a100")
        card = hw.discover("cluster")[0]
        with self.assertRaises(RuntimeError):
            hw.verify(dict(card, bdf="0000:05:00.0"), "llama-server")
        with self.assertRaises(RuntimeError):
            hw.gpu_env(dict(card, family="9070xt"))

    def test_desktop_uuid_isolation(self):
        with patch.object(hw, "_output", side_effect=[_A100 + _RTX, _RTX, _CUDA]):
            (card,) = hw.discover("desktop")
            self.assertEqual(card["id"], "rtx3080")
            self.assertEqual(card["bdf"], "0000:0f:00.0")
            self.assertEqual(hw.verify(card, "llama-server"), "CUDA0")
            self.assertEqual(card["driver"], "NVIDIA 580.10.15")
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0", "VK_ICD_FILENAMES": "bad"}):
            env = hw.gpu_env(card)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], _UUID)
            self.assertEqual(env["VK_DRIVER_FILES"], "/dev/null")
            self.assertEqual(env["VK_ICD_FILENAMES"], "/dev/null")
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], "-1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")

    def test_no_ti_laptop_a100_duplicate_ambiguous_or_malformed_desktop(self):
        for raw in [
            _A100,
            _RTX * 2,
            _RTX.replace("3080", "3080 Ti"),
            _RTX.replace("3080", "3080 Laptop GPU"),
            _RTX.replace(_UUID, "0"),
            "garbage",
        ]:
            with patch.object(hw, "_output", return_value=raw):
                with self.assertRaises(RuntimeError):
                    hw.discover("desktop")
        for bad in [
            _CUDA.replace("3080", "3080 Ti"),
            _CUDA + " CUDA1: NVIDIA A100\n",
            _CUDA + " Vulkan0: Radeon RX 9070 XT\n",
            "Available devices:\n  (none)\n",
        ]:
            with patch.object(hw, "_output", side_effect=[_RTX, _RTX, bad]):
                with self.assertRaises(RuntimeError):
                    hw.verify(hw.discover("desktop")[0], "llama-server")

    def test_probe_failures_abort(self):
        for error in (FileNotFoundError("missing"), subprocess.TimeoutExpired("x", 60)):
            with patch.object(subprocess, "run", side_effect=error):
                with self.assertRaises(RuntimeError):
                    hw.discover("desktop")
        with patch.object(
            subprocess,
            "run",
            return_value=subprocess.CompletedProcess([], 1, stdout=_RTX, stderr="driver error"),
        ):
            with self.assertRaisesRegex(RuntimeError, "driver error"):
                hw.discover("desktop")
        self.icd.unlink()
        with self.assertRaisesRegex(RuntimeError, "RADV"):
            hw.gpu_env(hw.discover("cluster")[0])


if __name__ == "__main__":
    unittest.main()
