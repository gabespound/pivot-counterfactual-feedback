"""Offline host integration tests with synthetic accelerator inventories."""

import contextlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pivot import bench, critic, hardware, layout, node, setup_host
from pivot.common import read, save, write_rows


def _cards(*backends):
    return [
        dict(
            id=f"gpu{i}", backend=backend, bdf=f"slot-{i}", name=f"sample {backend}",
            driver="sample", uuid=f"private-id-{i}", vram_mib=16384,
        )
        for i, backend in enumerate(backends)
    ]


class HostTests(unittest.TestCase):
    def setUp(self):
        ctx = contextlib.ExitStack()
        self.addCleanup(ctx.close)
        tmp = ctx.enter_context(tempfile.TemporaryDirectory())
        ctx.callback(os.chdir, Path.cwd())
        os.chdir(tmp)
        clean = {k: v for k, v in os.environ.items() if not k.startswith("PIVOT_")}
        ctx.enter_context(patch.dict(os.environ, clean, clear=True))
        self.devices = _cards("cuda", "vulkan", "cuda")
        self.discover = ctx.enter_context(patch.object(hardware, "discover", return_value=self.devices))
        self.binaries = {}
        for backend in ("cuda", "vulkan"):
            path = Path(tmp, f"server-{backend}")
            path.write_bytes(backend.encode())
            path.chmod(0o700)
            self.binaries[backend] = str(path)
        self.model = Path(tmp, "test.gguf")
        self.model.write_bytes(b"GGUF fixtures")
        self.host = setup_host.prepare(
            "local", model=str(self.model),
            server_cuda=self.binaries["cuda"], server_vulkan=self.binaries["vulkan"],
        )

        def verify(card, executable):
            backend = card["backend"]
            self.assertEqual(executable, self.binaries[backend])
            card.update(device_name="reported model", driver_version="runtime")
            return {"cuda": "CUDA0", "vulkan": "Vulkan0"}[backend]

        self.verify = ctx.enter_context(patch.object(hardware, "verify", side_effect=verify))
        ctx.enter_context(patch.object(hardware, "gpu_env", side_effect=lambda g: {"slot": g["bdf"]}))
        self.help = ctx.enter_context(patch.object(
            node.subprocess, "run",
            return_value=Mock(stdout="--fit --cache-ram --no-cache-prompt --no-webui --flash-attn"),
        ))
        ctx.enter_context(patch.object(node, "log"))
        self.run = "sample"
        self.rd = Path("runs", self.run)
        self.c = dict(
            seed=14, seeds=[3], limits=[1.1, 1.6], ask_cost=0.01, probe_cost=0.03,
            probe_reps=1, repeats=3,
            configs=[
                dict(name=f"case{i}", lanes=1 << i, batch=256, ubatch=128, flash="off")
                for i in range(3)
            ],
            blocks=[
                dict(name="tr", split="train", preview=[16, 8, 1], target=[32, 8, 1]),
                dict(name="te", split="test", preview=[16, 8, 2], target=[32, 8, 2]),
            ],
        )
        self.bind("gpu1")

    def bind(self, transfers=""):
        mapping = layout.bind({"local": self.discover.return_value}, {"local": transfers})["local"]
        os.environ["PIVOT_DEVICE_MAP"] = json.dumps(mapping)
        self.c["devices"] = list(mapping.values())
        save(self.rd / "config.json", self.c)

    def measure(self, server, model, device, env, q, work, repeats, seed, log_path, *, cancel, progress):
        self.assertEqual(model, str(self.model))
        index = int(env["slot"].split("-")[1])
        backend = self.devices[index]["backend"]
        self.assertEqual(server, self.binaries[backend])
        self.assertEqual(device, {"cuda": "CUDA0", "vulkan": "Vulkan0"}[backend])
        progress(2, 4)
        self.assertFalse(cancel.is_set())
        return [
            dict(workload=w["name"], rep=r, latency_ms=3, ttft_ms=1, wall_s=2, throughput=5)
            for w in work for r in range(repeats)
        ]

    def test_mixed_inventory_omits_private_paths_and_uuids(self):
        manifest, host, verified = node.inventory("local")
        self.assertEqual(len(verified), len(self.devices))
        self.assertEqual(self.verify.call_count, len(self.devices))
        self.assertEqual(self.help.call_count, len(self.binaries))
        self.assertEqual(host, self.host)
        self.assertEqual([g["role"] for g in manifest["gpus"]], ["primary", "transfer", "primary"])
        self.assertTrue(all(g["driver_version"] == "runtime" for g in manifest["gpus"]))
        self.assertNotIn("private-id", json.dumps(manifest))
        self.assertNotIn(str(self.model.parent), json.dumps(manifest))
        setup_host.verify_study_artifacts(manifest, "local")

    def test_mapping_cannot_replace_hardware_or_omit_devices(self):
        raw = json.loads(os.environ["PIVOT_DEVICE_MAP"])
        raw["gpu0"]["backend"] = "vulkan"
        os.environ["PIVOT_DEVICE_MAP"] = json.dumps(raw)
        with self.assertRaises(ValueError):
            node.inventory()
        del raw["gpu1"]
        os.environ["PIVOT_DEVICE_MAP"] = json.dumps(raw)
        with self.assertRaisesRegex(RuntimeError, "selected GPUs"):
            node.inventory()
        self.verify.assert_not_called()

    def test_both_binaries_verified_before_execution(self):
        Path(self.binaries["vulkan"]).write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "Server changed"):
            node.inventory()
        self.verify.assert_not_called()
        self.help.assert_not_called()

    def test_transfer_only_host_inventory(self):
        mapping = layout.bind(
            {"other": _cards("cuda"), "local": self.devices}, {"local": "0,1,2"}
        )
        os.environ["PIVOT_DEVICE_MAP"] = json.dumps(mapping["local"])
        manifest, _, _ = node.inventory()
        self.assertTrue(all(g["role"] == "transfer" for g in manifest["gpus"]))
        self.assertEqual(manifest["gpus"][0]["id"], "gpu1")

    def test_sweeps_resume_and_exclude_transfer_from_confirmation(self):
        with patch.object(bench, "measure", side_effect=self.measure) as measure:
            run = node.phase("local", self.run, "measure")
            self.assertEqual(len(run), len(self.devices) * len(self.c["configs"]) * 4 * 3)
            self.assertEqual({v["gpu"] for v in run}, set(layout.all_ids(self.c)))
            measure.reset_mock()
            self.assertEqual(node.phase("local", self.run, "measure"), run)
            measure.assert_not_called()
            confirm = node.phase("local", self.run, "confirm")
            self.assertEqual({v["gpu"] for v in confirm}, set(layout.primary_ids(self.c)))
            self.assertEqual({v["workload"] for v in confirm}, {"te-target"})
            self.assertEqual(measure.call_count, 2 * len(self.c["configs"]))
            self.assertEqual(len(confirm), measure.call_count * 2)
            cached = self.rd / "_host/local/measure/gpu0/case0.jsonl"
            cached.write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                node.phase("local", self.run, "measure")

    def test_one_device_includes_confirmation_and_handles_interrupt(self):
        self.discover.return_value = [self.devices[1]]
        self.bind()
        stop = threading.Event()
        stop.set()
        with patch.object(bench, "measure", side_effect=self.measure) as measure:
            with self.assertRaises(InterruptedError):
                node.phase("local", self.run, "measure", cancel=stop)
            measure.assert_not_called()
            for stage in ("measure", "confirm"):
                result = node.phase("local", self.run, stage)
                self.assertEqual({v["gpu"] for v in result}, {"gpu0"})

    def test_vote_partition_covers_all_cases_once_and_keeps_paired_hints(self):
        tasks = [{"case_id": f"c{i}{suffix}"} for i in range(6) for suffix in ("", "-hint")]
        write_rows(self.rd / "public.jsonl", tasks)

        def submit(url, items, lanes):
            return iter(dict(case_id=x["case_id"]) for x in items)

        with (
            patch.object(bench, "served", side_effect=lambda *a: contextlib.nullcontext("stub")),
            patch.object(critic, "run_queue", side_effect=submit) as queue,
        ):
            records = node.phase("local", self.run, "votes")
            self.assertEqual(queue.call_count, 2)
            owners = {r["case_id"]: r["judge_gpu"] for r in records}
            self.assertEqual(len(records), len(tasks))
            self.assertEqual(set(owners.values()), set(layout.primary_ids(self.c)))
            for i in range(6):
                self.assertEqual(owners[f"c{i}"], owners[f"c{i}-hint"])
            self.assertEqual(node.phase("local", self.run, "votes"), records)
            self.assertEqual(queue.call_count, 2)
            self.assertEqual(read(self.rd / "_host/local/votes/done.json")["count"], len(tasks))

    def test_local_votes_exclude_other_hosts_share(self):
        tasks = [{"case_id": f"c{i}"} for i in range(5)]
        write_rows(self.rd / "public.jsonl", tasks)
        self.c["devices"].append(dict(id="extra", family="other", role="primary"))
        save(self.rd / "config.json", self.c)
        remote = node._vote_queues(tasks, self.c)["extra"]
        with (
            patch.object(bench, "served", side_effect=lambda *a: contextlib.nullcontext("stub")),
            patch.object(critic, "run_queue", side_effect=lambda url, items, lanes: iter(items)),
        ):
            local = node.phase("local", self.run, "votes")
        self.assertTrue(remote)
        self.assertCountEqual([v["case_id"] for v in local + remote], [v["case_id"] for v in tasks])


if __name__ == "__main__":
    unittest.main()
