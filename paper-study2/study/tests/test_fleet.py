"""Exercise the two-host coordinator and cache import without SSH or GPUs."""

import contextlib
import io
import os
import shlex
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pivot import bench, fleet, hardware, node, transport
from pivot import setup_host as setup
from pivot.common import SLOTS, read, save
from pivot.design import confirm_config, workloads


def _trace(config, work, repeats):
    rows = []
    for w in work:
        for i in range(repeats):
            rows.append(
                dict(
                    config=config["name"],
                    workload=w["name"],
                    rep=i,
                    throughput=w["generate"] * w["concurrency"],
                    latency_ms=1000,
                    ttft_ms=2,
                    wall_s=1,
                    requests=[
                        dict(
                            client=j,
                            prompt_sha256="a" * 64,
                            prompt_tokens=w["prompt"],
                            generated_tokens=w["generate"],
                            offset_ms=0,
                            latency_ms=1000,
                            ttft_ms=2,
                        )
                        for j in range(w["concurrency"])
                    ],
                )
            )
    return rows


def _cluster(c):
    return [
        dict(r, gpu=g)
        for g in reversed(SLOTS[:-1])
        for q in c["configs"]
        for r in _trace(q, workloads(c), c["repeats"])
    ]


class FleetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        orig = Path.cwd()
        self.root = Path(temp.name) / "PIVOT2"
        self.root.mkdir()
        self.addCleanup(os.chdir, orig)
        os.chdir(self.root)
        ctx = contextlib.ExitStack()
        self.addCleanup(ctx.close)
        ctx.enter_context(contextlib.redirect_stderr(io.StringIO()))
        ctx.enter_context(patch.object(fleet, "ROOT", self.root))
        ctx.enter_context(patch.object(transport, "ROOT", self.root))
        ctx.enter_context(
            patch.dict(
                os.environ,
                {k: v for k, v in os.environ.items() if not k.startswith("PIVOT_")},
                clear=True,
            )
        )
        self.old = self.root.parent / "PIVOT"
        self.weights = self.old / ".local/models" / setup.MODEL_FILE
        self.server = self.old / f".local/build-{setup.LLAMA_TAG}-desktop/bin/llama-server"
        self.server.parent.mkdir(parents=True)
        self.weights.parent.mkdir(parents=True)
        self.server.write_bytes(b"mock executable")
        self.weights.write_bytes(b"GGUF payload")
        self.stamp = self.old / ".local/workspace"
        self.stamp.write_text("0123456789ab")
        ctx.enter_context(patch.object(setup, "MODEL_SHA", setup.sha256(self.weights)))
        ctx.enter_context(patch.dict(setup.V1_SERVER_SHA, desktop=setup.sha256(self.server)))
        ctx.enter_context(patch.object(setup, "_download_once", side_effect=AssertionError))
        self.build = ctx.enter_context(patch.object(setup, "_build", side_effect=AssertionError))
        self.machines = {}
        for role, cards in [("desktop", SLOTS[-1:]), ("cluster", SLOTS[:-1])]:
            self.machines[role] = dict(
                role=role,
                backend="CUDA" if role == "desktop" else "Vulkan",
                model_sha256=setup.MODEL_SHA,
                model_repo=setup.MODEL_REPO,
                model_revision=setup.MODEL_REV,
                server_sha256=setup.V1_SERVER_SHA[role],
                source=fleet.sourcehash(),
                gpus=[
                    dict(id=g, bdf=f"0000:0{i}:00.0", name=g, vram_mib=10240, driver="mock")
                    for i, g in enumerate(cards)
                ],
            )
        self.rd = self.root / "runs/study"
        self.config = dict(
            seed=8037,
            seeds=[101],
            limits=[1.05, 2.0],
            ask_cost=0.015,
            probe_cost=0.04,
            probe_reps=1,
            repeats=3,
            configs=[
                dict(name=f"q{i}", batch=512, ubatch=256, lanes=1 << i, flash="off")
                for i in range(3)
            ],
            blocks=[
                dict(name="a", split="train", preview=[32, 8, 1], target=[64, 8, 1]),
                dict(name="b", split="test", preview=[32, 8, 2], target=[64, 8, 2]),
            ],
        )
        save(self.rd / "config.json", self.config)

    def test_copy_verify_and_resume(self):
        host = setup.prepare("desktop", previous=self.old)
        setup.verify_study_artifacts(host, "desktop")
        self.assertTrue(os.access(host["server"], os.X_OK))
        self.assertEqual(host["model_sha256"], setup.MODEL_SHA)
        self.assertNotEqual(Path(host["model"]).stat().st_ino, self.weights.stat().st_ino)
        self.assertEqual(self.server.read_bytes(), b"mock executable")
        self.weights.unlink()
        self.server.unlink()
        self.assertEqual(setup.prepare("desktop", previous=self.old), host)
        Path(host["server"]).write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "digest"):
            setup.prepare("desktop", previous=self.old)

    def test_reject_unpinned_previous(self):
        self.server.write_bytes(b"unsafe")
        self.weights.write_bytes(b"GGUF wrong")
        self.build.side_effect = RuntimeError("fallback requested")
        with self.assertRaisesRegex(RuntimeError, "fallback requested"):
            setup.prepare("desktop", previous=self.old)
        self.assertFalse(Path(".local/host.json").exists())
        self.assertFalse(Path(".local/imported/llama-server").exists())
        self.assertFalse(Path(".local/models", setup.MODEL_FILE).exists())
        host = self.machines["cluster"]
        with self.assertRaisesRegex(RuntimeError, "pinned"):
            setup.verify_study_artifacts(dict(host, server_sha256="invalid"), "cluster")
        with self.assertRaisesRegex(RuntimeError, "GGUF"):
            setup.verify_study_artifacts(dict(host, model_sha256="invalid"), "cluster")

    def test_previous_workspace_and_distinct_namespace(self):
        previous, cluster = fleet._previous()
        self.assertEqual(previous, self.old)
        self.assertEqual(cluster, "../pivot-7334bfa0693b-0123456789ab")
        with patch.object(transport.Remote, "run") as cmd:
            r = transport.Remote()
            r.setup(cluster)
            self.assertEqual(shlex.split(cmd.call_args.args[0])[-2:], ["--previous", cluster])
            self.assertTrue(r.dir.startswith(".local/share/pivot2-"))
            self.assertEqual(transport.Remote().dir, r.dir)
        self.stamp.write_text("../../wrong")
        self.assertIsNone(fleet._previous()[1])
        self.assertFalse(Path("../PIVOT/.local/host.json").exists())

    def test_prepare_uses_cached_pins_but_checks_fresh_hardware(self):
        with (
            patch.object(fleet, "Remote") as make,
            patch.object(hardware, "discover") as discover,
            patch.object(node, "inventory", return_value=(self.machines["desktop"], {}, [])),
        ):
            remote = make.return_value
            remote.doctor.return_value = self.machines["cluster"]
            self.assertEqual(fleet.prepare(), (remote, self.machines))
            remote.setup.assert_called_once_with(fleet._previous()[1])
            remote.deploy.assert_called_once()
            discover.assert_called_once_with("desktop")
            remote.setup.reset_mock()
            self.machines["cluster"]["gpus"][0]["bdf"] = self.machines["cluster"]["gpus"][1]["bdf"]
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                fleet.prepare(install=False)
            remote.setup.assert_not_called()

    def test_sweep_resume_digest_and_confirmation(self):
        remote = Mock(cancel=threading.Event())
        started = threading.Event()

        def run_cluster(rd, stage, inventory):
            started.set()
            self.assertEqual(inventory, self.machines["cluster"])
            return _cluster(self.config if stage == "measure" else confirm_config(self.config))

        remote.job.side_effect = run_cluster
        host = {"server": "fake", "model": "fake"}
        info = (self.machines["desktop"], host, [({"id": "rtx3080"}, "CUDA0")])
        calls = []

        def run_desktop(
            server, model, dev, env, config, work, repeats, seed, log, *, cancel, progress
        ):
            self.assertTrue(started.wait(1))
            self.assertFalse(cancel.is_set())
            calls.append(config["name"])
            if len(calls) == 2:
                raise RuntimeError("simulated interruption")
            progress(25, 100)
            return _trace(config, work, repeats)

        with (
            patch.object(node, "inventory", return_value=info),
            patch.object(hardware, "gpu_env", return_value={}),
            patch.object(bench, "measure", side_effect=run_desktop),
        ):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                fleet.measure(remote, self.machines, self.rd)
            self.assertTrue(remote.cancel.is_set())
            remote.cancel.clear()
            output = fleet.measure(remote, self.machines, self.rd)
            self.assertEqual(len(output), 8 * 3 * 4 * 3)
            self.assertEqual(len(calls), 4)
            self.assertEqual(calls[1], calls[2])
            self.assertEqual(len(set(calls)), 3)
            self.assertEqual(read(self.rd / "_host/desktop/measure/rtx3080.status")["done"], 3)
            self.assertEqual(output[0]["gpu"], sorted(SLOTS)[0])
            other = fleet.measure(remote, self.machines, self.rd, stage="confirm")
            self.assertEqual(len(calls), 4)
            self.assertEqual(len(other), 7 * 3 * 2)
            self.assertEqual(set(r["gpu"] for r in other), set(SLOTS[:-1]))
            path = self.rd / "_host/desktop/measure/rtx3080" / (calls[0] + ".jsonl")
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                fleet.measure(remote, self.machines, self.rd)

    def test_cluster_error_stops_desktop_and_preserves_cause(self):
        remote = Mock(cancel=threading.Event())
        remote.job.side_effect = RuntimeError("remote fault")

        def run(*args, **kwargs):
            self.assertTrue(kwargs["cancel"].wait(2))
            raise InterruptedError("early stop")

        with patch.object(node, "phase", side_effect=run):
            with self.assertRaisesRegex(RuntimeError, "remote fault"):
                fleet.measure(remote, self.machines, self.rd)

    def test_invalid_path_or_partial_data(self):
        remote = Mock(cancel=threading.Event())
        with self.assertRaisesRegex(ValueError, "directory"):
            fleet.measure(remote, self.machines, self.root / "foo")
        with self.assertRaisesRegex(ValueError, "confirm"):
            fleet.measure(remote, self.machines, self.rd, stage="votes")
        remote.job.assert_not_called()
        remote.job.return_value = _cluster(confirm_config(self.config))[:-1]
        with self.assertRaisesRegex(ValueError, "Missing"):
            fleet.measure(remote, self.machines, self.rd, stage="confirm")


if __name__ == "__main__":
    unittest.main()
