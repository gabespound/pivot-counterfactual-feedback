"""Offline device selection tests using invented device names and disposable sysfs."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from uuid import UUID

from pivot import hardware as hw


def cuda_row(i, name="Test Accelerator"):
    return f"{i}, 00000000:{176+i:02x}:00.0, GPU-{UUID(int=i+1)}, {name}, {4096+i}, 1.0\n"


def vulkan_card(root, bus, driver="amdgpu"):
    path = root / f"0000:{bus:02x}:00.0"
    (path / "drm" / "renderD128").mkdir(parents=True)
    (path / "vendor").write_text("0x1234")
    (path / "device").write_text("0x4321")
    (path / "driver").symlink_to(root / driver)
    return path


def vk_properties(card):
    return f"""GPU0:
    deviceName = Test Graphics (Mesa)
    vendorID = 0x1234
    deviceID = 0x4321
    pciDomain = 0
    pciBus = {int(card['bdf'][5:7], 16)}
    pciDevice = 0
    pciFunction = 0
    driverVersion = 123
    """


def server(label, name):
    return f"Available devices:\n  {label}: {name} (4096 MiB, 4000 MiB free)\n"


class HardwareTests(unittest.TestCase):
    def start(self, context):
        self.addCleanup(context.stop)
        return context.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.start(patch.dict(os.environ, {}, clear=True))
        self.start(patch.object(hw, "_SYS_PCI", self.root))
        self.smi = self.start(patch.object(hw.shutil, "which", return_value=None))
        self.out = self.start(patch.object(hw, "_output", return_value=""))

    def cuda(self, number=2):
        self.smi.return_value = "/test/smi"
        self.out.return_value = "".join(cuda_row(i) for i in range(number))

    def test_no_fallback(self):
        self.assertEqual(hw.inventory(), [])
        with self.assertRaisesRegex(RuntimeError, "No visible GPUs"):
            hw.discover()

    def test_arbitrary_count_selection_and_order(self):
        self.cuda(12)
        self.assertEqual(len(hw.inventory()), 12)
        self.assertEqual([g["id"] for g in hw.discover()], ["gpu0"])
        os.environ["PIVOT_GPUS"] = "11, gpu2, 0000:b5:00.0"
        self.assertEqual([g["id"] for g in hw.discover()], ["gpu11", "gpu2", "gpu5"])
        self.assertEqual(hw.trainer()["id"], "gpu11")
        os.environ["PIVOT_TRAIN_GPU"] = "1"
        self.assertEqual(hw.trainer()["id"], "gpu1")
        os.environ["PIVOT_GPUS"] = "all"
        self.assertEqual(len(hw.discover()), 12)

    def test_unspecified_memory_on_unified_device(self):
        self.cuda(1)
        self.out.return_value = cuda_row(0).replace("4096", "[N/A]")
        self.assertIsNone(hw.discover()[0]["vram_mib"])

    def test_invalid_selection(self):
        self.cuda()
        for bad in ("gpu3", "-1", "0,,1", "gpu0,0", "0,0000:b0:00.0", "all,1", ""):
            with self.subTest(value=bad), patch.dict(os.environ, PIVOT_GPUS=bad):
                with self.assertRaises(RuntimeError):
                    hw.discover()
        os.environ["PIVOT_TRAIN_GPU"] = "0,1"
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            hw.trainer()

    def test_training_pool_requires_one_runtime(self):
        self.cuda()
        vulkan_card(self.root, 209)
        os.environ["PIVOT_TRAIN_GPUS"] = "1,0"
        self.assertEqual([g["id"] for g in hw.trainers()], ["gpu1", "gpu0"])
        self.assertEqual(hw.trainer()["id"], "gpu1")
        with patch.dict(os.environ, PIVOT_TRAIN_GPU="1"):
            with self.assertRaisesRegex(RuntimeError, "not both"):
                hw.trainers()
        with patch.dict(os.environ, PIVOT_TRAIN_GPUS="all"):
            with self.assertRaisesRegex(RuntimeError, "same backend"):
                hw.trainers()

    def test_cuda_mask_and_uuid(self):
        self.cuda(4)
        os.environ["CUDA_VISIBLE_DEVICES"] = "3,0"
        self.assertEqual([g["cuda_index"] for g in hw.inventory()], ["3", "0"])
        first = hw.discover()[0]
        child = hw.gpu_env(first, training=True)
        self.assertEqual(child["CUDA_VISIBLE_DEVICES"], "GPU-" + str(UUID(int=4)))
        self.assertEqual(child["PIVOT_TRAIN_BACKEND"], "cuda")
        self.assertEqual(child["PIVOT_TRAIN_BDF"], first["bdf"])
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3,0")
        self.assertNotIn("ROCR_VISIBLE_DEVICES", child)
        os.environ["CUDA_VISIBLE_DEVICES"] = first["uuid"]
        self.assertEqual(len(hw.inventory()), 1)
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,-1,3"
        self.assertEqual(len(hw.inventory()), 1)
        for mask in ("", "-1"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask):
                self.assertEqual(hw.inventory(), [])
        for mask in ("GPU-0", "18", "0,0", "0,,2"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=mask):
                with self.assertRaises(RuntimeError):
                    hw.inventory()

    def test_reject_ambiguous_or_bad_cuda_inventory(self):
        self.cuda()
        for raw in (cuda_row(0) * 2, cuda_row(0).replace("GPU-", "BAD-"), "garbage",
                    cuda_row(0) + cuda_row(1).replace("b1:", "b0:")):
            self.out.return_value = raw
            with self.assertRaises(RuntimeError):
                hw.inventory()

    def test_cuda_server_identity(self):
        self.cuda()
        first = dict(hw.discover()[0], id="renamed", family="custom")
        raw = self.out.return_value
        good = server("CUDA0", first["name"])
        self.out.side_effect = [raw, good]
        self.assertEqual(hw.verify(first, "/test/server"), "CUDA0")
        self.assertEqual(self.out.call_args.args[1]["CUDA_VISIBLE_DEVICES"], first["uuid"])
        for other in (good + "CUDA1: Unexpected\n", server("CUDA0", "Other"),
                      server("Vulkan0", first["name"]), "(none)"):
            self.out.side_effect = [raw, other]
            with self.assertRaises(RuntimeError):
                hw.verify(first, "/test/server")
        self.out.side_effect = [cuda_row(1)]
        with self.assertRaisesRegex(RuntimeError, "selection changed"):
            hw.verify(first, "/test/server")

    def test_generic_vulkan_devices(self):
        one = vulkan_card(self.root, 193, "xe")
        two = vulkan_card(self.root, 195)
        (two / "product_name").write_text("Test Graphics")
        (two / "mem_info_vram_total").write_text(str(13 * 1024 ** 3))
        os.environ["PIVOT_GPUS"] = "all"
        gpu, card = hw.discover()
        self.assertEqual(gpu["bdf"], one.name)
        self.assertIsNone(gpu["vram_mib"])
        self.assertEqual(card["vram_mib"], 13 * 1024)
        self.assertEqual(card["name"], "Test Graphics")
        self.assertEqual(hw.trainer(), card)
        os.environ["PIVOT_TRAIN_GPU"] = "0"
        with self.assertRaisesRegex(RuntimeError, "training device"):
            hw.trainer()
        os.environ.update(GGML_VK_VISIBLE_DEVICES="99", DRI_PRIME="0", LLAMA_ARG_DEVICE="bad")
        env = hw.gpu_env(gpu)
        self.assertEqual(env["DRI_PRIME"], "pci-0000_c1_00_0!")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
        self.assertEqual(os.environ["DRI_PRIME"], "0")
        self.assertNotIn("GGML_VK_VISIBLE_DEVICES", env)
        self.assertNotIn("LLAMA_ARG_DEVICE", env)

    def test_vulkan_pci_and_server_identity(self):
        vulkan_card(self.root, 193)
        card = hw.discover()[0]
        vk = vk_properties(card)
        listed = server("Vulkan0", "Test Graphics (Mesa)")
        self.out.side_effect = [vk, listed]
        self.assertEqual(hw.verify(card, "/test/server"), "Vulkan0")
        self.assertEqual(card["driver_version"], "123")
        for bad in (vk + vk, vk.replace("193", "194"), vk.replace("pciBus", "missing"),
                    vk.replace("0x1234", "0x9999"), vk.replace("0x4321", "0xabcd")):
            self.out.side_effect = [bad]
            with self.assertRaises(RuntimeError):
                hw.verify(card, "/test/server")
        self.out.side_effect = [vk, listed.replace("Mesa", "Other")]
        with self.assertRaises(RuntimeError):
            hw.verify(card, "/test/server")

    def test_rocm_ordinal_is_resolved_by_pci_and_rechecked(self):
        import json
        for bus in (193, 194):
            vulkan_card(self.root, bus)
        a, b = hw.inventory()
        self.out.return_value = json.dumps([b["bdf"], a["bdf"]])
        env = hw.gpu_env(a, training=True, python="training-python")
        self.assertEqual(self.out.call_args.args[0][0], "training-python")
        self.assertEqual(env["PIVOT_TRAIN_BACKEND"], "rocm")
        self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "1")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("HIP_VISIBLE_DEVICES", env)
        with patch.dict(os.environ, ROCR_VISIBLE_DEVICES="4,6"):
            self.assertEqual(hw.gpu_env(a, training=True)["ROCR_VISIBLE_DEVICES"], "6")
        torch = NS(cuda=Mock(), version=NS(hip="test", cuda=None))
        torch.cuda.device_count.return_value = 1
        with patch.dict(os.environ, env), patch.object(hw, "_hip_addresses") as find:
            find.return_value = [a["bdf"]]
            hw.check_training_device(torch)
            find.return_value = [b["bdf"]]
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                hw.check_training_device(torch)

    def test_cuda_preflight_uses_driver_pci_when_no_torch_uuid(self):
        self.cuda()
        gpu = hw.trainer()
        torch = NS(cuda=Mock(), version=NS(cuda="test", hip=None))
        torch.cuda.device_count.return_value = 1
        torch.cuda.get_device_properties.return_value = NS()
        with patch.dict(os.environ, hw.gpu_env(gpu, training=True)), patch.object(hw.ctypes, "CDLL") as load:
            lib = load.return_value
            lib.cuInit.return_value = lib.cuDeviceGet.return_value = 0

            def query(buf, n, device):
                buf.value = gpu["bdf"].encode()
                return 0

            lib.cuDeviceGetPCIBusId.side_effect = query
            hw.check_training_device(torch)
            torch.cuda.get_device_properties.return_value = NS(uuid=gpu["uuid"])
            hw.check_training_device(torch)
            torch.cuda.get_device_properties.return_value = NS(uuid=str(UUID(int=123)))
            with self.assertRaisesRegex(RuntimeError, "UUID"):
                hw.check_training_device(torch)

    def test_command_failures(self):
        for error in (OSError("missing"), subprocess.TimeoutExpired("tool", 90)):
            with patch.object(subprocess, "run", side_effect=error):
                with self.assertRaises(RuntimeError):
                    _REAL_OUTPUT(["tool"], {})


_REAL_OUTPUT = hw._output
if __name__ == "__main__":
    unittest.main()
