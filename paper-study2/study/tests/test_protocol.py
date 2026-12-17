"""Protocol regressions. All measurements and training labels in these tests are fixtures."""

import copy
from collections import Counter, defaultdict
from itertools import product
import unittest
from pivot import design, inference, tasks, treatments, workflow, scale
from pivot import layout
from pivot.common import ROOT
from tools.make_design import generate


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = tasks.config(True)
        cls.data = design.synthetic(cls.c)
        cls.work = workflow.Work(ROOT, cls.c, cls.data, True)
        cls.ev = cls.work.ev
        cls.confirm = design.synthetic(design.confirm_config(cls.c))
        cls.groups = defaultdict(dict)
        for r in cls.ev:
            cls.groups[r["group"]][r["price"]] = r

    def test_schedule(self):
        c = tasks.config()
        self.assertEqual(c, generate())
        self.assertEqual(Counter(b["split"] for b in c["blocks"]), dict(train=24, test=36))
        jobs = list(workflow.schedule(c))
        self.assertEqual(len(set(jobs)), 78)
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertTrue(set(product(c["sizes"], tasks.ARMS, c["seeds"])) <= set(jobs))
        self.assertEqual(sum(a.startswith("reverse_") for _, a, _ in jobs), 10)
        # Demo training has two regimes. Evaluation adds a second menu, remaps and fee sweeps.
        devices = len(layout.all_ids(self.c))
        self.assertEqual(len(self.work.tr), len(layout.primary_ids(self.c)) * 2 * self.c["cases_per_cell"])
        self.assertEqual(len(self.ev), 3 * devices * 2 * 2 * (4 * 2 + len(tasks.PRICES) - 1))
        self.assertEqual(len(self.work.rep), 3 * devices * self.c["cases_per_cell"])
        self.assertTrue(all(r["kind"] == "neutral" for r in self.work.rep))

    def test_no_reuse_and_reversed_menu(self):
        w = self.work
        a, b = ({v for r in t for v in r["names"]} for t in (w.tr, w.reverse))
        self.assertFalse(a & b)
        self.assertEqual(len(a), 6)
        self.assertEqual(len(b), 6)
        for x, y in zip(w.tr, w.reverse, strict=True):
            for key in ("mapping", "unit", "p", "regime", "ask_cost", "probe_cost"):
                self.assertEqual(x[key], y[key])
            self.assertEqual(
                [q[2] for q in x["features"]["settings"]], [q[2] for q in y["features"]["settings"]]
            )
        self.assertFalse(set(x["block"] for x in self.ev) & set(x["block"] for x in w.tr))
        primary = set(layout.primary_ids(self.c))
        self.assertTrue(all(r["gpu"] in primary for r in w.tr + w.reverse + w.orig))
        for r in self.ev:
            self.assertTrue(set(r["names"]) <= (a if r["menu"] == "seen" else b))
        for corrupted in [dict(self.c, configs=self.c["configs"][:6] * 2), dict(self.c, priors=[0.5])]:
            with self.assertRaises((ValueError, AssertionError)):
                tasks.check(corrupted)

    def test_single_device_full_analysis(self):
        c = dict(self.c, devices=[dict(id="gpu0", family="generic", role="primary")])
        work = workflow.Work(ROOT, c, design.synthetic(c), True)
        self.assertEqual({r["split"] for r in work.ev}, {"test"})
        output = {}
        main = work.analyze(design.synthetic(design.confirm_config(c)), output.__setitem__)
        self.assertTrue(main["primary"])
        self.assertNotIn("transfer,", output["summary.csv"])
        self.assertNotIn("Held-out devices", output["report.html"])

    def test_noncontiguous_holdouts(self):
        devices = [
            dict(id="gpu0", family="sample", role="transfer"),
            dict(id="gpu1", family="sample", role="primary"),
            dict(id="gpu2", family="other", role="transfer"),
        ]
        c = dict(self.c, devices=devices)
        work = workflow.Work(ROOT, c, design.synthetic(c), True)
        self.assertEqual({r["gpu"] for r in work.tr + work.orig + work.reverse}, {"gpu1"})
        self.assertEqual({r["gpu"] for r in work.ev if r["split"] == "transfer"}, {"gpu0", "gpu2"})
        self.assertEqual({r["gpu"] for r in work.ev if r["split"] == "test"}, {"gpu1"})
        with self.assertRaises(ValueError):
            treatments.pairs_for([dict(work.tr[0], gpu="gpu0")], c)
        with self.assertRaises(ValueError):
            treatments.pairs_for([dict(work.tr[0], gpu="other")], c)

    def test_no_test_outcome_leakage(self):
        # Alter only the audit responses of test targets, leaving previews and probes fixed.
        data = copy.deepcopy(self.data)
        held = {b["name"] + "-target" for b in self.c["blocks"] if b["split"] == "test"}
        for row in data:
            if (
                row["workload"] in held
                and row["rep"] >= self.c["probe_reps"]
                and row["config"] in ("cfg1", "new4")
            ):
                row["throughput"] *= 45
                row["ttft_ms"] *= 0.01
        tr, ev = tasks.build(data, self.c)
        self.assertEqual(self.work.tr, tr)
        self.assertTrue(any(a["expected"] != b["expected"] for a, b in zip(self.ev, ev)))
        for x, y in zip(self.ev, ev, strict=True):
            for k in ("prompt", "mapping", "features", "heuristic", "state"):
                self.assertEqual(x[k], y[k])
            for a, b in zip(x["worlds"], y["worlds"]):
                self.assertEqual(
                    [a[op]["picked"] for op in design.OPS], [b[op]["picked"] for op in design.OPS]
                )
        with self.assertRaises(ValueError):
            treatments.pairs_for(self.ev, self.c)
        with self.assertRaises(ValueError):
            workflow.verify_data(self.data, self.c, sim=False)

    def test_price_and_action_twins(self):
        matched = 0
        for twins in self.groups.values():
            r = twins["center"]
            self.assertTrue(
                all(r["mapping"][x] != twins["remap"]["mapping"][x] for x in design.LETTERS)
            )
            self.assertEqual(twins["remap"]["expected"], r["expected"])
            if len(twins) == 2:
                continue
            matched += 1
            self.assertEqual(
                {(t["ask_cost"], t["probe_cost"]) for t in twins.values()},
                set(product(*self.c["eval_prices"])),
            )
            for name, t in twins.items():
                for k in ("state", "names", "features", "regime", "p", "heuristic"):
                    self.assertEqual(r[k], t[k])
                if name != "remap":
                    self.assertEqual(r["mapping"], t["mapping"])
                    strip = lambda z: [l for l in z["prompt"].splitlines() if " fee " not in l]
                    self.assertEqual(strip(r), strip(t))
            for op in ["ask", "probe1", "probe2"]:
                k = "ask" if op == "ask" else "probe"
                self.assertGreaterEqual(twins[k + "_low"]["expected"][op], r["expected"][op])
                self.assertLessEqual(twins[k + "_high"]["expected"][op], r["expected"][op])
        self.assertEqual(matched, 3 * len(layout.all_ids(self.c)) * 4)

    def test_randomization_controls(self):
        for k, labels in self.work.labels.items():
            f = next(v for v in self.work.flips if v["seed"] == k)
            self.assertGreater(f["flips"], 0)
            orig = treatments.samples(self.work.tr, labels, "terminal")
            for arm in tasks.ARMS:
                tr = treatments.samples(self.work.tr, labels, arm)
                key = lambda s: (s["prompt"], frozenset((s["chosen"], s["rejected"])))
                self.assertEqual(list(map(key, orig)), list(map(key, tr)))
                if arm in ("random", "margin", "composition"):
                    self.assertEqual(sum(v["terminal"] != v[arm] for v in labels), f["flips"])
                scale._inputs("1.5B", arm, k, tr, self.work.prompts[0], self.c["adapter"])

            def counts(arm, strat):
                return Counter(strat(v) for v in labels if v["terminal"] != v[arm])

            strata = lambda v: v["margin_bin"]
            self.assertEqual(counts("margin", strata), counts("counterfactual", strata))

            def direction(v):
                x, y = v["action_a"], v["action_b"]
                return (v["regime"], x, y) if v["terminal"] == v["a"] else (v["regime"], y, x)

            self.assertEqual(counts("composition", direction), counts("counterfactual", direction))

    def test_winner_depends_on_magnitude(self):
        # The first action wins often but loses substantially in the rarer state.
        row = dict(self.work.tr[0], p=0.8)
        x, y = row["mapping"]["A"], row["mapping"]["B"]
        row["worlds"] = [
            {a: dict(reward=(r if a == x else 0.5)) for a in design.OPS} for r in [0.53, 0.10]
        ]
        row["expected"] = {
            a: 0.8 * row["worlds"][0][a]["reward"] + 0.2 * row["worlds"][1][a]["reward"]
            for a in design.OPS
        }
        self.assertIn((y, x), inference._conflicts(row))
        (rec,) = treatments.pairs_for([row], self.c)
        self.assertEqual(rec["win"], "A")
        self.assertEqual(rec["counterfactual"], rec["b"])
        self.assertAlmostEqual(rec["gap"], -0.056)

    def test_measurement_confirmation_freezes_all_commitments(self):
        idx = {r["case_id"]: r for r in self.ev}
        extra = tasks.confirmation(self.ev, self.confirm, self.c)
        self.assertEqual(len(extra), sum(r["split"] == "test" for r in self.ev))
        for q in extra:
            r = idx[q["case_id"]]
            self.assertEqual(q["prompt"], r["prompt"])
            for x, y in zip(r["worlds"], q["worlds"]):
                for op in design.OPS:
                    for k in ("picked", "cost"):
                        self.assertEqual(x[op][k], y[op][k])

    def test_price_and_assignment_estimators(self):
        ev = inference.Evaluation(self.ev, [])
        output = {r["case_id"]: "ask" if r["price"] == "ask_high" else "keep" for r in self.ev}
        ev.add("rule", "perverse", 0, output)
        for r in ev.blockdata:
            self.assertAlmostEqual(r["assignment_gain"] + r["expected_regret"], r["shuffled_regret"])
            self.assertAlmostEqual(r["assignment_gain"], 0)
        for r in ev.rates:
            self.assertEqual(r["nonmonotone"], r["n"] if r["family"] == "ask" else 0)
        for r in ev.price_rows:
            self.assertGreaterEqual(r["adaptation_headroom"] + 1e-9, r["adaptation_gain"])
            if r["price"] != "ask_high":
                self.assertEqual(r["adaptation_gain"], 0.0)
        with self.assertRaises(ValueError):
            inference.collapse(ev.blockdata + [ev.blockdata[-1]])
        with self.assertRaises(ValueError):
            inference.Evaluation(self.ev[1:], [])

    def test_crossover_and_paired_seed_axes(self):
        # Menu difficulty alone must produce no penalty in the two-way crossover.
        from types import SimpleNamespace

        stats = SimpleNamespace(blockdata=[], price_rows=[])
        for b, k, m, arm in product(
            ["b1", "b2", "b3"],
            self.c["seeds"],
            ["seen", "unseen"],
            [
                "terminal",
                "counterfactual",
                "random",
                "margin",
                "composition",
                "win",
                "forecast",
                "always_ask",
                "ridge",
                "preview_voi",
                "keep",
                "reverse_counterfactual",
                "reverse_terminal",
            ],
        ):
            if arm in ("forecast", "always_ask", "ridge", "preview_voi", "keep") and k != 101:
                continue
            key = dict(
                block=b,
                seed=k if arm not in ("forecast", "always_ask", "ridge", "preview_voi", "keep") else 0,
                split="test",
                menu=m,
                regime="capacity",
                method=arm,
            )
            value = (0.6 if m == "unseen" else 0.2) + (
                0.1 if arm.endswith("terminal") and k == 101 else 0
            )
            for sz in (
                ["rule"]
                if key["seed"] == 0
                else ["1.5B"]
                if arm.startswith("reverse_")
                else ["0.5B", "1.5B"]
            ):
                stats.blockdata.append(dict(key, size=sz, **{f: value for f in inference.FIELDS}))
        rows = inference.contrasts(stats, self.c)
        (main,) = [r for r in rows if r["primary"]]
        self.assertAlmostEqual(main["estimate"], -0.05)
        self.assertAlmostEqual(main["lo"], main["hi"])
        self.assertLess(main["crossed_lo"], main["crossed_hi"])
        crosses = [r["estimate"] for r in rows if r["id"].endswith("_crossover")]
        self.assertEqual(len(crosses), 2)
        for z in crosses:
            self.assertAlmostEqual(z, 0)
