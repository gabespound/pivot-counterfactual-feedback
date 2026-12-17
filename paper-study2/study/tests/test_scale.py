"""Test both policy sizes, parallel workers, supervision isolation, resume and score-only replay."""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from pivot import scale as s
from pivot.common import read, save

PAIR = dict(prompt="train query", chosen="D", rejected="A", choices="ABCDEF")
GPU = dict(id="gpu0", family="example", bdf="slot-a", training_backend="cuda")
SECOND = dict(GPU, id="gpu1", bdf="slot-b")
IDENTITY = dict(python="3.12.1", versions=s.setup.PINS, backend="cuda", runtime="12",
                device="Example GPU", dtype="torch.float32")
HAS_ML = all(importlib.util.find_spec(n) for n in ("torch", "tokenizers", "transformers", "peft"))


class TestScale(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(s, "ROOT", self.root))
        self.logs = self.stack.enter_context(patch.object(s, "log"))
        self.path = self.root / "runs/study"
        self.stack.enter_context(patch.dict(os.environ, PIVOT_PREVIOUS=str(self.root / "v1")))
        os.environ.pop("PIVOT_POLICY_DIR", None)
        os.environ.pop("PIVOT_POLICY_LARGE_DIR", None)

    def test_qwen_independent_pins(self):
        self.assertNotEqual(s.policy_id("0.5B")["revision"], s.policy_id("1.5B")["revision"])
        for key, (repo, rev, files) in s.POLICIES.items():
            self.assertEqual(repo, "Qwen/Qwen2.5-" + key + "-Instruct")
            self.assertRegex(rev, r"^[0-9a-f]{40}$")
            self.assertEqual(set(files), {"config.json", "tokenizer_config.json", "tokenizer.json",
                                           "model.safetensors"})
            for name, (size, sha) in files.items():
                self.assertRegex(sha, r"^[0-9a-f]{64}$")
                self.assertGreater(size, 0)
        self.assertEqual(s.POLICIES["1.5B"][2]["model.safetensors"][0], 3087467144)

    def test_pinned_setup_reuse_and_revalidation(self):
        old = self.root / "v1/.local"
        prior = old / "qwen-policy"
        prior.mkdir(parents=True)
        (prior / "weights").write_bytes(b"a")
        specs = {k: ("repo" + k, "rev" + k,
                     {"weights": (1, hashlib.sha256(data).hexdigest())})
                 for k, data in (("0.5B", b"a"), ("1.5B", b"b"))}
        calls = []
        def download(name, dst, n, *, repo, revision):
            calls.append((name, repo, revision))
            dst.write_bytes(b"b")

        def runtime(base, install, previous, *, gpu):
            self.assertEqual(previous, old)
            self.assertIn(gpu, (GPU, SECOND))
            return sys.executable, IDENTITY

        with (patch.object(s, "POLICIES", specs),
              patch.object(s.hardware, "trainer", return_value=GPU),
              patch.object(s.setup, "FILES", specs["0.5B"][2]),
              patch.object(s.setup, "_download", side_effect=download),
              patch.object(s.setup, "_runtime", side_effect=runtime),
              patch.object(s.setup, "_ensure_venv", side_effect=AssertionError)):
            with self.assertRaisesRegex(RuntimeError, "Missing"):
                s.prepare(False)
            ident = s.prepare()
            self.assertEqual(calls, [("weights", "repo1.5B", "rev1.5B")])
            self.assertNotIn(str(old), str(ident))
            self.assertEqual(s.prepare(False), ident)
            models = read(self.root / ".local/scale.json")["paths"]
            self.assertEqual((prior / "weights").read_bytes(), b"a")
            (Path(models["1.5B"]) / "weights").write_bytes(b"x")
            with self.assertRaisesRegex(RuntimeError, "Invalid policy file"):
                s.prepare()
            (Path(models["0.5B"]) / "unexpected.py").touch()
            with self.assertRaisesRegex(RuntimeError, "Unexpected policy"):
                s.prepare()

    def test_multi_device_runtime_metadata(self):
        with patch.object(s.setup, "_runtime", return_value=(sys.executable, IDENTITY)), patch.object(
            s.setup, "_probe_device", return_value=dict(IDENTITY, dtype="torch.bfloat16")
        ), patch.object(s, "_model", return_value=self.root):
            info = s.prepare(gpus=[GPU, SECOND])
            self.assertEqual([g["dtype"] for g in info["devices"]], ["torch.float32", "torch.bfloat16"])
            self.assertNotIn(str(self.root), str(info))
            self.assertNotIn(GPU["bdf"], str(info))
            self.assertEqual(read(self.root / ".local/scale.json")["addresses"], ["slot-a", "slot-b"])
            for bad in ([], [GPU, GPU], [GPU, dict(SECOND, training_backend="rocm")]):
                with self.assertRaises(ValueError):
                    s.prepare(gpus=bad)

    def test_preflight_respects_user_batches_and_device(self):
        save(self.root / "configs/followup.json", dict(
            adapter=dict(batch_size=1, eval_batch_size=3, max_length=1024)
        ))
        scores = {"a": [1.] * 6}

        def fit(rd, size, method, seed, train, prompts, opts, *, gpu):
            self.assertEqual(gpu, SECOND)
            self.assertEqual(len(train), 1)
            self.assertEqual(len(prompts), 3)
            self.assertEqual(opts["eval_batch_size"], 3)
            save(s._dest(rd, size, method, seed) / "metrics.json",
                 dict(optimizer_steps=1, trainable_params=1, peak_allocated_bytes=100))
            return scores

        (self.root / ".local").mkdir()
        with patch.object(s, "fit", side_effect=fit), patch.object(
            s, "rescore", return_value=scores
        ) as rescore:
            self.assertEqual(s.preflight(gpu=SECOND), {size: 100 for size in s.POLICIES})
            self.assertTrue(all(call.kwargs["gpu"] == SECOND for call in rescore.call_args_list))

    def test_local_arguments(self):
        self.assertEqual(s._verify_reload({"x": [16.] * 6}, {"x": [16.125] * 6}), .125)
        self.assertIn("Warning", self.logs.call_args.args[0])
        with self.assertRaisesRegex(RuntimeError, "drift"):
            s._verify_reload({"x": [16.] * 6}, {"x": [16.5] * 6})
        for example in ([], [dict(PAIR, chosen="A")], [dict(PAIR, choices="ABCD")]):
            with self.assertRaises(ValueError):
                s.fit(self.path, "1.5B", "arm", 1, example, {"a": "test"}, {})
        with self.assertRaises(ValueError):
            s.fit(self.path, "1.5B", "base", 4, [PAIR], {"a": "test"}, {})
        for size, name in (("1.5B", "../"), ("tiny", "arm")):
            with self.assertRaises(ValueError):
                s.fit(self.path, size, name, 1, [PAIR], {"a": "q"}, {})
        for scores in ({"a": [0.0] * 7}, {"A": [0] * 6}, {"a": [float("nan")] * 6}):
            with self.assertRaises(ValueError):
                s._check_scores(scores, {"a": "test"})

    def simulate(self, fit, *, device="Example GPU"):
        def launch(cmd, env, **kw):
            self.assertEqual(cmd[0], sys.executable)
            self.assertEqual(env["PIVOT_TRAIN_BACKEND"], "cuda")
            self.assertNotIn("PYTHONPATH", env)
            s._worker(Path(cmd[-1]))

        def child(gpu, training=False, python=None):
            self.assertIn(gpu, (GPU, SECOND))
            self.assertTrue(training)
            self.assertEqual(python, sys.executable)
            return {"PIVOT_TRAIN_BACKEND": "cuda", "PYTHONPATH": "untrusted"}

        save(self.root / ".local/scale.json", dict(
            identity={"policies": {k: s.policy_id(k) for k in s.POLICIES}, "versions": s.setup.PINS,
                      "backend": "cuda", "devices": [dict(device=device, dtype="torch.float32")] * 2},
            addresses=[GPU["bdf"], SECOND["bdf"]], executable=sys.executable,
            paths={"0.5B": "unused", "1.5B": "unused"}))
        self.stack.enter_context(patch.object(s.hardware, "trainer", return_value=GPU))
        self.stack.enter_context(patch.object(s.hardware, "gpu_env", side_effect=child))
        self.stack.enter_context(patch.object(s, "_verified_model"))
        self.stack.enter_context(patch.object(s.adapter, "fit_and_score", side_effect=fit))
        return self.stack.enter_context(patch.object(subprocess, "run", side_effect=launch))

    def test_two_independent_jobs_can_run_concurrently(self):
        rendezvous = Barrier(2, timeout=5)

        def fake(model, train, prompts, seed, path, config, *, load_dir):
            rendezvous.wait()
            metrics = dict(config=config, n_train=0, n_eval=len(prompts), seed=seed,
                           versions=s.setup.PINS, device="Example GPU", dtype="torch.float32")
            return dict(metrics=metrics, scores=[dict.fromkeys(s.ACTIONS, 1.) for p in prompts])

        self.simulate(fake)
        with ThreadPoolExecutor(max_workers=2) as workers:
            jobs = [workers.submit(s.fit, self.path, "0.5B", "base", i, [], {"a": "test"}, {},
                                   gpu=gpu) for i, gpu in enumerate((GPU, SECOND))]
            for i, job in enumerate(jobs):
                self.assertEqual(job.result(), {"a": [1.] * 6})
                metrics = read(s._dest(self.path, "0.5B", "base", i) / "metrics.json")
                self.assertEqual(metrics["training_device_index"], i)

    def test_reject_unchecked_training_slot(self):
        self.simulate(AssertionError("unexpected fit"))
        with self.assertRaisesRegex(RuntimeError, "not checked"):
            s.fit(self.path, "0.5B", "base", 2, [], {"a": "test"}, {}, gpu=dict(GPU, bdf="unseen"))

    def test_portable_resume_rescore_and_replay(self):
        def fake(model, train, prompts, seed, path, config, *, load_dir):
            if train:
                self.assertIsNone(load_dir)
                save(Path(path) / "adapter_config.json", {})
                (Path(path) / "adapter_model.safetensors").write_bytes(b"adapter")
            metrics = dict(config=config, n_train=len(train), n_eval=len(prompts), seed=seed,
                           versions=s.setup.PINS, device="Example GPU", dtype="torch.float32")
            return dict(metrics=metrics, scores=[dict.fromkeys(s.ACTIONS, float(p)) for p in prompts])

        run = self.simulate(fake)
        args = (self.path, "1.5B", "matched", 113)
        query = {"z": "0.7", "a": "0.2"}
        expected = {"a": [0.2] * 6, "z": [0.7] * 6}
        self.assertEqual(s.fit(*args, [PAIR], query, {}), expected)
        self.assertEqual(s.fit(*args, [PAIR], query, {}), expected)
        self.assertEqual(s.replay(*args, [PAIR], query, {}), expected)
        self.assertEqual(run.call_count, 1)
        with self.assertRaisesRegex(ValueError, "Fit inputs changed"):
            s.fit(*args, [PAIR], {"x": "0.7"}, {})
        with self.assertRaisesRegex(ValueError, "Fit inputs changed"):
            s.replay(*args, [dict(PAIR, rejected="B")], query, {})
        with self.assertRaisesRegex(ValueError, "Fit inputs changed"):
            s.replay(*args, [PAIR], query, {"beta": 0.19})
        self.assertEqual(s.rescore(*args, {"p": "0.4"}, "extra"), {"p": [0.4] * 6})
        self.assertEqual(s.rescore(*args, {"p": "0.4"}, "extra"), {"p": [0.4] * 6})
        self.assertEqual(run.call_count, 2)
        dst = s._dest(*args)
        (dst / "adapter/adapter_model.safetensors").write_bytes(b"tamper")
        with self.assertRaisesRegex(ValueError, "Adapter changed"):
            s.rescore(*args, {"p": "0.4"}, "extra")
        shutil.rmtree(dst / "adapter")
        self.assertEqual(s.rescore_replay(*args, {"p": "0.4"}, "extra"), {"p": [0.4] * 6})
        self.assertEqual(s.replay(*args, [PAIR], query, {}), expected)
        with self.assertRaises(FileNotFoundError):
            s.rescore(*args, {"p": "0.4"}, "another")
        save(dst / "predictions.json", {})
        with self.assertRaisesRegex(ValueError, "Altered"):
            s.replay(*args, [PAIR], query, {})

    def test_interruption_has_no_committed_fit(self):
        self.simulate(RuntimeError("interrupted"))
        args = (self.path, "1.5B", "base", 19)
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            s.fit(*args, [], {"x": "test"}, {})
        self.assertFalse(s._dest(*args).exists())

    @unittest.skipUnless(HAS_ML, "Tiny local Qwen training needs the ML packages")
    def test_real_tiny_dpo_reload(self):
        try:
            from test_adapter import TestTinyTraining
        except ImportError:
            from tests.test_adapter import TestTinyTraining
        TestTinyTraining.setUpClass()
        self.addCleanup(TestTinyTraining.doClassCleanups)
        import torch
        import peft
        import transformers
        versions = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                        peft=peft.__version__)

        def cpu_model(model, train, prompts, seed, path, cfg, *, load_dir):
            return s.adapter._run(TestTinyTraining.base, train, prompts, seed, path, cfg,
                                  "cpu", load_dir=load_dir)
        args = (self.path, "0.5B", "arm", 21)
        with patch.dict(s.setup.PINS, versions):
            self.simulate(cpu_model, device="test-cpu")
            queries = {"a": "test", "b": "test test"}
            out = s.fit(*args, [PAIR] * 3, queries, dict(epochs=1, lr=.01))
            self.assertEqual(out, s.rescore(*args, queries, "again"))
            self.assertEqual(out, s.rescore_replay(*args, queries, "again"))
            self.assertNotEqual(out, s.fit(self.path, "0.5B", "base", 21, [], queries, {}))
