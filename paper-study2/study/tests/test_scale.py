"""Two-model setup, supervision isolation, deterministic resume and score-only replay."""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from pivot import scale as s
from pivot.common import read, save

PAIR = dict(prompt="train query", chosen="D", rejected="A", choices="ABCDEF")
GPU = dict(id="rtx3080", family="rtx3080", name="NVIDIA GeForce RTX 3080",
           bdf="0000:01:00.0", uuid="GPU-12345678-1111-2222-3333-444444444444")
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

        def existing(env, path):
            if path == old / "venv":
                return "3.12.1", s.setup.PINS

        with (patch.object(s, "POLICIES", specs),
              patch.object(s.setup, "FILES", specs["0.5B"][2]),
              patch.object(s.setup, "_download", side_effect=download),
              patch.object(s, "_existing", side_effect=existing),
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

    def simulate(self, fit):
        def launch(cmd, env, **kw):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], GPU["uuid"])
            self.assertEqual(env["HIP_VISIBLE_DEVICES"], "-1")
            s._worker(Path(cmd[-1]))
        save(self.root / ".local/scale.json", dict(
            identity={"policies": {k: s.policy_id(k) for k in s.POLICIES}},
            executable=sys.executable, paths={"0.5B": "unused", "1.5B": "unused"}))
        self.stack.enter_context(patch.object(s.hardware, "discover", return_value=[GPU]))
        self.stack.enter_context(patch.object(s, "_verified_model"))
        self.stack.enter_context(patch.object(s.adapter, "fit_and_score", side_effect=fit))
        return self.stack.enter_context(patch.object(subprocess, "run", side_effect=launch))

    def test_portable_resume_rescore_and_replay(self):
        def fake(model, train, prompts, seed, path, config, *, load_dir):
            if train:
                self.assertIsNone(load_dir)
                save(Path(path) / "adapter_config.json", {})
                (Path(path) / "adapter_model.safetensors").write_bytes(b"adapter")
            metrics = dict(config=config, n_train=len(train), n_eval=len(prompts), seed=seed,
                           versions=s.setup.PINS)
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
        self.simulate(cpu_model)
        args = (self.path, "0.5B", "arm", 21)
        with patch.dict(s.setup.PINS, versions):
            queries = {"a": "test", "b": "test test"}
            out = s.fit(*args, [PAIR] * 3, queries, dict(epochs=1, lr=.01))
            self.assertEqual(out, s.rescore(*args, queries, "again"))
            self.assertEqual(out, s.rescore_replay(*args, queries, "again"))
            self.assertNotEqual(out, s.fit(self.path, "0.5B", "base", 21, [], queries, {}))
