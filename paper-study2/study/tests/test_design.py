"""The estimand, data split, and projection sent to the models are part of the API."""

import unittest
from collections import Counter
from copy import deepcopy

from pivot import design as d
from pivot.common import ROOT, SLOTS, read
from pivot.experiment import decisions, training_log


class DesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = read(ROOT / "configs/pilot.json")
        cls.data = d.synthetic(cls.c)
        cls.cases = d.build_cases(cls.data, cls.c)

    def test_balanced_holdout(self):
        study = read(ROOT / "configs/study.json")
        d.validate(study)

        def shapes(c):
            return {tuple(b[k]) for b in c["blocks"] for k in ["preview", "target"]}

        self.assertFalse(shapes(self.c) & shapes(study))
        for key in ["preview", "target"]:

            def concurrency(split):
                return Counter(b[key][2] for b in study["blocks"] if b["split"] == split)

            self.assertEqual(concurrency("train"), concurrency("test"))
        self.assertEqual(len(d.workloads(d.confirm_config(study))), 12)

    def test_split_integrity_and_matched_hints(self):
        train, ev = decisions(self.cases)
        self.assertEqual(len(train), 126)
        self.assertEqual(len(ev), 288)
        self.assertEqual({x["gpu"] for x in train}, set(SLOTS[:-1]))
        self.assertTrue(all((x["gpu"] == "rtx3080") == (x["split"] == "transfer") for x in ev))
        index = {x["case_id"]: x for x in ev}
        for ex in ev:
            if ex["kind"] == "hint":
                continue
            other = index[ex["case_id"] + "-hint"]
            self.assertNotEqual(other["prompt"], ex["prompt"])
            for key in ["mapping", "pair", "state", "worlds", "expected"]:
                self.assertEqual(ex[key], other[key])

    def test_training_access(self):
        diag = training_log(self.cases)
        self.assertGreater(diag["changed_labels"], 0)
        a, b = [d.samples_for(self.cases, arm) for arm in ("counterfactual", "terminal")]
        self.assertEqual(len(a), len(b))
        for r, s in zip(a, b):
            self.assertEqual(r["prompt"], s["prompt"])
            self.assertEqual(set(r), {"prompt", "choices", "chosen", "rejected"})
            self.assertEqual({r["chosen"], r["rejected"]}, {s["chosen"], s["rejected"]})
        self.assertEqual(len(d.samples_for(self.cases, "bandit")), 126)

    def test_held_out_waves_cannot_change_public_prompt(self):
        data = deepcopy(self.data)
        for r in data:
            if r["workload"].endswith("target") and r["rep"] >= self.c["probe_reps"]:
                r["throughput"] *= 7
                r["ttft_ms"] *= 2
        changed = d.build_cases(data, self.c)
        self.assertNotEqual(changed[0]["worlds"], self.cases[0]["worlds"])
        for a, b in zip(self.cases, changed):
            self.assertEqual(a["prompt"], b["prompt"])
            self.assertEqual(set(d.public(a)), {"case_id", "seed", "prompt", "pair"})

    def test_no_measurement_substitution(self):
        for data in [
            self.data[1:],
            self.data + self.data[:1],
            [dict(self.data[0], ttft_ms=float("nan"))] + self.data[1:],
        ]:
            with self.assertRaises(ValueError):
                d.validate_observations(data, self.c)
        with self.assertRaises(ValueError):
            d.ensure_hardware_completeness(self.data, self.c)

    def test_known_value_of_asking(self):
        # The speedup is real, but option 1 only meets the permissive limit.
        table = [(100, 10), (200, 15), (90, 25)]
        cfg = self.c
        configs = {q["name"]: q for q in cfg["configs"]}
        ex = d.episode(
            "demo",
            "test",
            "xtx1",
            cfg["blocks"][0],
            list(configs)[:3],
            configs,
            table,
            table,
            table,
            0.8,
            0,
            dict(zip(d.LETTERS, d.OPS)),
            ["A", "B"],
            cfg,
        )
        strict, loose = ex["worlds"]
        self.assertTrue(strict["ship1"]["violation"])
        self.assertEqual(strict["ship1"]["reward"], 0)
        self.assertEqual(loose["ship1"]["reward"], 1)
        self.assertEqual(strict["probe1"]["picked"], "cfg0")
        self.assertEqual(loose["probe1"]["picked"], "cfg0")
        self.assertAlmostEqual(ex["expected"]["ask"], 0.985)
        self.assertAlmostEqual(ex["expected"]["keep"], 0.9)
        self.assertAlmostEqual(ex["expected"]["ship1"], 0.2)

    def test_confirmation_does_not_redecide(self):
        cc = d.confirm_config(self.c)
        remeasure = [r for r in d.synthetic(cc) if r["gpu"] != "rtx3080"]
        policy = [d.score(c, "A", "test", 0) for c in self.cases if c["split"] == "test"]
        next_pass = d.rescore_confirm(policy, self.cases, remeasure, self.c)
        self.assertTrue(any(a["reward"] != b["reward"] for a, b in zip(policy, next_pass)))
        for a, b in zip(policy, next_pass, strict=True):
            for key in ["action", "letter", "picked", "case_id", "cost"]:
                self.assertEqual(a[key], b[key])
            self.assertEqual(b["split"], "confirmation")
        with self.assertRaises(ValueError):
            d.rescore_confirm(policy, self.cases, remeasure[:-1], self.c)
