"""The estimand, data split, and projection sent to the models are part of the API."""

import unittest
from collections import Counter
from copy import deepcopy

from pivot import design as d
from pivot import layout
from pivot.common import ROOT, read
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
        blocks = Counter(b["split"] for b in self.c["blocks"])
        count = self.c["cases_per_cell"]
        primary = set(layout.primary_ids(self.c))
        transfer = set(layout.transfer_ids(self.c))
        self.assertEqual(len(train), blocks["train"] * count * len(primary))
        self.assertEqual(len(ev), 2 * blocks["test"] * count * len(primary | transfer))
        self.assertEqual({x["gpu"] for x in train}, primary)
        self.assertTrue(all((x["gpu"] in transfer) == (x["split"] == "transfer") for x in ev))
        index = {x["case_id"]: x for x in ev}
        for ex in ev:
            if ex["kind"] == "hint":
                continue
            other = index[ex["case_id"] + "-hint"]
            self.assertNotEqual(other["prompt"], ex["prompt"])
            for key in ["mapping", "pair", "state", "worlds", "expected"]:
                self.assertEqual(ex[key], other[key])

    def test_configurable_devices_and_holdouts(self):
        # Device family is explicit. Never infer it from digits in a slot identifier.
        for count, held in ((1, ()), (4, (0, 2)), (12, ())):
            devices = [
                dict(id=f"gpu{i}", family=f"group{i % 2}", role="transfer" if i in held else "primary")
                for i in range(count)
            ]
            c = dict(self.c, devices=devices)
            d.validate(c)
            initial = d.synthetic(c)
            train, ev = decisions(d.build_cases(initial, c))
            confirmed = d.synthetic(d.confirm_config(c))
            primary = {r["id"] for r in devices if r["role"] == "primary"}
            test_only = {r["id"] for r in devices if r["role"] == "transfer"}
            self.assertEqual({r["gpu"] for r in train}, primary)
            self.assertEqual({r["gpu"] for r in ev if r["split"] == "test"}, primary)
            self.assertEqual({r["gpu"] for r in ev if r["split"] == "transfer"}, test_only)
            self.assertEqual({r["gpu"] for r in confirmed}, primary)
            names = {r["id"]: r["family"] for r in devices}
            self.assertTrue(all(r["family"] == names[r["gpu"]] for r in train + ev))

    def test_invalid_device_layout(self):
        one = dict(id="gpu0", family="generic", role="primary")
        for devices in ([], [one, one], [dict(one, role="transfer")], [dict(one, role="bad")]):
            with self.assertRaises(ValueError):
                d.validate(dict(self.c, devices=devices))

    def test_training_access(self):
        diag = training_log(self.cases)
        self.assertGreater(diag["changed_labels"], 0)
        a, b = [d.samples_for(self.cases, arm) for arm in ("counterfactual", "terminal")]
        self.assertEqual(len(a), len(b))
        for r, s in zip(a, b):
            self.assertEqual(r["prompt"], s["prompt"])
            self.assertEqual(set(r), {"prompt", "choices", "chosen", "rejected"})
            self.assertEqual({r["chosen"], r["rejected"]}, {s["chosen"], s["rejected"]})
        self.assertEqual(len(d.samples_for(self.cases, "bandit")), diag["training_cases"])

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
            layout.primary_ids(cfg)[0],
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
        remeasure = d.synthetic(cc)
        policy = [d.score(c, "A", "test", 0) for c in self.cases if c["split"] == "test"]
        next_pass = d.rescore_confirm(policy, self.cases, remeasure, self.c)
        self.assertTrue(any(a["reward"] != b["reward"] for a, b in zip(policy, next_pass)))
        for a, b in zip(policy, next_pass, strict=True):
            for key in ["action", "letter", "picked", "case_id", "cost"]:
                self.assertEqual(a[key], b[key])
            self.assertEqual(b["split"], "confirmation")
        with self.assertRaises(ValueError):
            d.rescore_confirm(policy, self.cases, remeasure[:-1], self.c)
