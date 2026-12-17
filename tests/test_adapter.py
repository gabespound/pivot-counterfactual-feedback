"""Offline tests. ML dependencies enable tiny random-weight CPU training tests."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pivot import adapter as a

VALID = "GPU-11111111-8888-aaaa-9999-bbbbbbbbbbbb"
PAIR = dict(prompt="test", choices=["A", "P", "F"], chosen="P", rejected="A")
HAS_ML = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "peft", "transformers", "tokenizers", "safetensors")
)


class TestAdapter(unittest.TestCase):
    def test_action_set_and_options(self):
        self.assertEqual(a._validate([PAIR], ["test"], {})["mode"], "dpo")
        for change in (
            {"choices": ["A", "P", "P"]},
            {"chosen": "a"},
            {"chosen": "A"},
            {"rejected": "Q"},
            {"choices": ["AB", "P"]},
            {"prompt": "  "},
        ):
            with self.assertRaises(ValueError):
                a._validate([PAIR | change], [], {})
        for bad in ({"lr": math.inf}, {"alpha": -1}, {"batch_size": True}, {"accum": 0}):
            with self.assertRaises(ValueError):
                a._validate([], [], bad)

    def test_visibility_guard(self):
        cases = {
            "cuda": ("CUDA_VISIBLE_DEVICES", ["", "0", "all", "GPU-123", VALID + "," + VALID]),
            "rocm": ("ROCR_VISIBLE_DEVICES", ["", "-1", "all", "0,1", "GPU-xx"]),
        }
        for backend, (selector, bad_values) in cases.items():
            for bad in bad_values:
                with self.subTest(backend=backend, selector=bad), patch.dict(
                    os.environ, {"PIVOT_TRAIN_BACKEND": backend, selector: bad}, clear=True
                ), self.assertRaises(RuntimeError):
                    a.fit_and_score("ignored", [], ["q"], 1, "ignored", {})

    def test_validate_one_gpu_for_each_torch_backend(self):
        for backend in ("cuda", "rocm"):
            cuda = Mock()
            cuda.is_available.return_value = True
            cuda.device_count.return_value = 1
            cuda.get_device_name.return_value = "Any accelerator"
            version = SimpleNamespace(
                cuda="12" if backend == "cuda" else None, hip="6" if backend == "rocm" else None
            )
            torch = SimpleNamespace(version=version, cuda=cuda)
            mask = {"CUDA_VISIBLE_DEVICES": VALID} if backend == "cuda" else {"ROCR_VISIBLE_DEVICES": "2"}
            with patch.dict(os.environ, mask | {"PIVOT_TRAIN_BACKEND": backend}, clear=True), patch(
                "pivot.hardware.check_training_device"
            ) as identity:
                a._check_gpu(torch)
                identity.assert_called_once_with(torch)
                cuda.get_device_capability.assert_not_called()
                for count in (0, 2):
                    cuda.device_count.return_value = count
                    with self.assertRaisesRegex(RuntimeError, "exactly one"):
                        a._check_gpu(torch)
                cuda.device_count.return_value = 1
                cuda.is_available.return_value = False
                with self.assertRaises(RuntimeError):
                    a._check_gpu(torch)
                cuda.is_available.return_value = True
                torch.version = SimpleNamespace(cuda=None, hip=None)
                with self.assertRaisesRegex(RuntimeError, "PyTorch build"):
                    a._check_gpu(torch)

    def test_dtype_follows_capability_or_explicit_selection(self):
        torch = SimpleNamespace(cuda=Mock(), bfloat16="bf16", float32="fp32")
        probe = torch.cuda.is_bf16_supported
        with patch.dict(os.environ, PIVOT_TRAIN_DTYPE="auto"):
            probe.return_value = False
            self.assertEqual(a._gpu_dtype(torch), "fp32")
            probe.assert_called_once_with(including_emulation=False)
            os.environ["PIVOT_TRAIN_DTYPE"] = "bf16"
            with self.assertRaises(RuntimeError):
                a._gpu_dtype(torch)
            probe.return_value = True
            self.assertEqual(a._gpu_dtype(torch), "bf16")
            os.environ["PIVOT_TRAIN_DTYPE"] = "fp32"
            self.assertEqual(a._gpu_dtype(torch), "fp32")
            os.environ["PIVOT_TRAIN_DTYPE"] = "bad-format"
            with self.assertRaises(ValueError):
                a._gpu_dtype(torch)


    def test_no_truncation_no_split_tokens(self):
        tok = Mock()
        tok.apply_chat_template.return_value = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, "No truncation"):
            a._encode(tok, "abc", 2)
        self.assertFalse(tok.apply_chat_template.call_args.kwargs["truncation"])
        tok.encode.return_value = [1, 2]
        with self.assertRaises(ValueError):
            a._label_tokens(tok)


@unittest.skipUnless(HAS_ML, "Install the adapter dependencies to enable real CPU smoke tests")
class TestTinyTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        guard = patch.dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            ROCR_VISIBLE_DEVICES="",
            HIP_VISIBLE_DEVICES="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        guard.start()
        cls.addClassCleanup(guard.stop)
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(20)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.base = cls.root / "base"
        words = ["[PAD]", "[UNK]", "[EOS]", "test", "assistant"] + list(a.LETTERS)
        core = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
        core.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=core, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
        )
        tokenizer.chat_template = "{{ messages[0]['content'] + ' assistant' }}"
        tokenizer.save_pretrained(cls.base)
        config = Qwen2Config(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            attention_dropout=0.0,
            pad_token_id=0,
            bos_token_id=2,
            eos_token_id=2,
        )
        Qwen2ForCausalLM(config).save_pretrained(cls.base, safe_serialization=True)

    def run_one(self, samples, name="output", **opts):
        prompts = ["test", "test test test", "test"]
        cfg = a._validate(
            samples,
            prompts,
            dict(rank=2, alpha=4, batch_size=2, eval_batch_size=3, epochs=2, lr=0.01, accum=2) | opts,
        )
        res = a._run(self.base, samples, prompts, 12, self.root / name, cfg, "cpu")
        json.dumps(res, allow_nan=False)
        self.assertEqual(list(res["scores"][0]), list(a.LETTERS))
        self.assertEqual(res["scores"][0], res["scores"][2])
        return res

    def test_dpo_and_baseline(self):
        baseline = self.run_one([])
        self.assertEqual(baseline["metrics"]["optimizer_steps"], 0)
        batches = self.run_one([], eval_batch_size=1)
        for p, q in zip(baseline["scores"], batches["scores"]):
            for key in a.LETTERS:
                self.assertAlmostEqual(p[key], q[key], places=5)
        dpo = self.run_one([PAIR] * 5, "dpo")
        m = dpo["metrics"]
        self.assertEqual(m["optimizer_steps"], 4)
        self.assertGreater(m["mean_margin_gain"], 0)
        self.assertNotEqual(dpo["scores"][0], baseline["scores"][0])
        self.assertTrue((self.root / "dpo" / "adapter_model.safetensors").is_file())
        self.assertEqual(self.run_one([PAIR] * 5, "replicate"), dpo)

    def test_bandit_smoke(self):
        sample = dict(prompt="test", choices=["B", "D"], rewards=dict(B=1.0, D=-1.0))
        result = self.run_one([sample] * 3, "bandit", mode="bandit")
        m = result["metrics"]
        self.assertEqual(m["method"], "bandit_reinforce")
        self.assertNotIn("reference_preference_accuracy", m)
        self.assertEqual(len(m["draws"]), 6)
        self.assertEqual(len(m["epoch_rewards"]), 2)
        running = 0.0
        for n, draw in enumerate(m["draws"]):
            self.assertIn(draw["action"], sample["choices"])
            self.assertEqual(draw["reward"], sample["rewards"][draw["action"]])
            self.assertAlmostEqual(draw["baseline"], running / n if n else 0.0)
            running += draw["reward"]
        self.assertEqual(self.run_one([sample] * 3, "replica", mode="bandit"), result)

    def test_only_drawn_reward_is_accessed(self):
        import torch

        class Payoff:
            def __init__(self):
                self.calls = []

            def __getitem__(self, action):
                self.calls.append(action)
                return 1.0

        rewards = Payoff()
        # Illegal logits are far higher. Neither sampling nor gradient may use them.
        x = torch.tensor([[0.0, 100.0, 0.0] + [100.0] * 13], requires_grad=True)
        draws = []
        samples = [dict(choices=["A", "C"], prompt="test", rewards=rewards)]
        a._validate(samples, [], {"mode": "bandit"})
        loss, _ = a._bandit_loss(torch, x, samples, [0], 0, random.Random(4), draws, 0.0)
        loss.backward()
        self.assertEqual(rewards.calls, [draws[0]["action"]])
        self.assertEqual(draws[0]["probability"], 0.5)
        self.assertEqual(x.grad[0, 1].item(), 0.0)
        self.assertEqual(x.grad[0, a.LETTERS.index(draws[0]["action"])].item(), -0.5)


if __name__ == "__main__":
    unittest.main()
