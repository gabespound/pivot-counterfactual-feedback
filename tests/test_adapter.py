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
        for bad in ("", "0", "all", "GPU-123", VALID + "," + VALID):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=bad), self.assertRaises(RuntimeError):
                a.fit_and_score("ignored", [], ["q"], 1, "ignored", {})

    @patch.dict(os.environ, CUDA_VISIBLE_DEVICES=VALID)
    def test_strict_cuda_guard(self):
        cuda = Mock()
        cuda.device_count.return_value = 1
        cuda.get_device_capability.return_value = (8, 6)
        torch = SimpleNamespace(version=SimpleNamespace(cuda="12.8"), cuda=cuda)
        for bad in ("NVIDIA A100-SXM4-80GB", "NVIDIA GeForce RTX 3080 Ti", "AMD RX 9070 XT"):
            cuda.get_device_name.return_value = bad
            with self.assertRaises(RuntimeError):
                a._check_gpu(torch)
        cuda.get_device_name.return_value = "NVIDIA GeForce RTX 3080"
        a._check_gpu(torch)
        cuda.device_count.return_value = 2
        with self.assertRaises(RuntimeError):
            a._check_gpu(torch)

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
