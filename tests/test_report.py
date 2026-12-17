import csv
import random
import re
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from pivot.report import write_report


def observations():
    # The two blocks contain unequal numbers of cases. Each case has two seeds.
    rows = []
    for split in ("test", "transfer"):
        for case in range(4):
            for seed in (0, 1):
                for method in ("process", "terminal", "keep"):
                    regret = {
                        "process": (0.1 if case < 3 else 0.6) + 0.1 * seed,
                        "terminal": 0.7 if case < 3 else 0.2,
                        "keep": 0.45,
                    }[method]
                    if split == "transfer":
                        regret = 0.25
                    rows.append(
                        dict(
                            method=method,
                            seed=seed,
                            case_id=str(case),
                            split=split,
                            block="common" if case < 3 else "rare",
                            kind="mix",
                            family="sample",
                            gpu="gpu1",
                            regret=regret,
                            throughput=24,
                            violation=(method == "process" and case == 3),
                            optimal=False,
                            action="ask",
                            picked="c1",
                            baseline_regret=0.45,
                            cost=0.05,
                        )
                    )
    return rows


class ReportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.meta = dict(
            simulated=True,
            run_id="pilot",
            primary_pair=["process", "terminal"],
            bootstrap=400,
            seed=8,
            title="Example",
        )
        self.rows = observations()

    def make(self, rows=None):
        write_report(self.rows if rows is None else rows, str(self.folder), self.meta)
        return (self.folder / "report.html").read_text(encoding="utf-8")

    def read(self, name):
        with (self.folder / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def test_split_and_equal_block_weighting(self):
        self.make()
        records = self.read("summary.csv")
        self.assertEqual(len(records), 6)
        process = next(r for r in records if r["split"] == "test" and r["method"] == "process")
        self.assertEqual(process["n_cases"], "4")
        self.assertEqual(process["n_blocks"], "2")
        self.assertEqual(process["n_seeds"], "2")
        self.assertAlmostEqual(float(process["regret"]), 0.4)
        self.assertAlmostEqual(float(process["violation"]), 0.5)
        self.assertAlmostEqual(float(process["regret_lo"]), 0.15)
        self.assertAlmostEqual(float(process["regret_hi"]), 0.65)
        self.assertEqual(process["simulated"], "True")
        contrasts = self.read("contrasts.csv")
        self.assertEqual(len(contrasts), 6)
        primary = [r for r in contrasts if r["primary"] == "True"]
        self.assertEqual(len(primary), 2)
        d = primary[0]
        self.assertEqual((d["split"], d["left"], d["right"]), ("test", "process", "terminal"))
        self.assertEqual(d["blocks_lower"], d["blocks_higher"])
        self.assertAlmostEqual(float(d["delta_regret"]), -0.05)
        self.assertAlmostEqual(float(d["delta_violation"]), 0.5)
        self.assertAlmostEqual(float(d["omit_one_min"]), -0.55)
        self.assertAlmostEqual(float(d["omit_one_max"]), 0.45)
        self.assertEqual(float(primary[1]["delta_regret"]), 0)

    def test_draws_are_paired(self):
        for row in self.rows:
            row["regret"] = (0 if row["block"] == "common" else 0.5) + (
                0.25 if row["method"] == "terminal" else 0
            )
        self.make()
        primary = self.read("contrasts.csv")[0]
        # Despite large marginal uncertainty, every block has the same difference.
        self.assertAlmostEqual(float(primary["delta_regret_hi"]), -0.25)
        self.assertAlmostEqual(float(primary["delta_regret_lo"]), -0.25)

    def test_determinism_and_safe_markup(self):
        self.meta["title"] = '<img src=x onerror="alert(1)">'
        for r in self.rows:
            r["block"] += "&<script>"
        html = self.make()
        self.assertIn("SIMULATED DATA", html)
        self.assertIn("Only 2 workload blocks", html)
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)
        svg = re.findall(r"<svg.*?</svg>", html, flags=re.S)
        self.assertEqual(len(svg), 8)
        for chart in svg:
            ElementTree.fromstring(chart)
        original = {p.name: p.read_bytes() for p in self.folder.iterdir()}
        random.Random(321).shuffle(self.rows)
        self.make()
        self.assertEqual(original, {p.name: p.read_bytes() for p in self.folder.iterdir()})

    def test_incomplete_and_duplicate_grid(self):
        invalid = [
            self.rows[:-1],
            self.rows + self.rows[:1],
            [r for r in self.rows if not (r["method"] == "keep" and r["split"] == "test")],
            [],
            [{**self.rows[0], "block": "changed"}] + self.rows[1:],
        ]
        for rows in invalid:
            with self.subTest(n=len(rows)), self.assertRaises(ValueError):
                self.make(rows)

    def test_invalid_values(self):
        for k, v in [
            ("regret", float("nan")),
            ("regret", -0.1),
            ("regret", 1.00001),
            ("throughput", float("inf")),
            ("violation", "False"),
            ("block", ""),
            ("optimal", 2),
            ("seed", True),
        ]:
            with self.subTest(k=k, value=v), self.assertRaises(ValueError):
                self.make([{**self.rows[0], k: v}] + self.rows[1:])

    def test_custom_pair_single_block(self):
        self.meta.update(simulated=False, primary_pair=["terminal", "process"])
        html = self.make([r for r in self.rows if r["block"] == "rare" and r["method"] != "keep"])
        self.assertIn("Only one workload block", html)
        self.assertNotIn("SIMULATED DATA", html)
        pairs = self.read("contrasts.csv")
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0]["delta_regret_lo"], "")
        self.assertAlmostEqual(float(pairs[0]["delta_regret"]), -0.45)
        self.assertEqual(pairs[0]["omit_one_min"], "")

    def test_intervals_off(self):
        self.meta["bootstrap"] = 0
        html = self.make()
        self.assertIn("Interval calculation was disabled", html)
        self.assertEqual(self.read("contrasts.csv")[0]["delta_regret_hi"], "")

    def test_unsupported_primary(self):
        self.meta["primary_pair"] = ["typo", "process"]
        with self.assertRaises(ValueError):
            self.make()

    def test_hints_are_matched_and_excluded_from_primary(self):
        neutral = [dict(r, kind="neutral", expected_regret=0.123) for r in self.rows]
        hints = [
            dict(
                r,
                kind="hint",
                case_id=r["case_id"] + "-hint",
                regret=0.9,
                action="keep" if r["seed"] == 0 else r["action"],
                picked="c2" if r["seed"] == 0 and r["block"] == "rare" else r["picked"],
            )
            for r in neutral
            if r["split"] == "test"
        ]
        html = self.make(neutral + hints)
        self.assertIn("time to first token", html)
        self.assertIn("Deployment flip", html)
        process = [r for r in self.read("summary.csv") if r["method"] == "process"]
        self.assertAlmostEqual(float(process[0]["regret"]), 0.4)
        self.assertAlmostEqual(float(process[0]["expected_regret"]), 0.123)
        self.assertEqual(process[0]["n_cases"], "4")
        self.assertEqual(process[0]["n_hint_pairs"], "4")
        self.assertEqual(process[1]["n_hint_pairs"], "0")
        self.assertEqual(process[1]["hint_pick_flip"], "")
        self.assertAlmostEqual(float(process[0]["hint_action_flip"]), 0.5)
        self.assertAlmostEqual(float(process[0]["hint_pick_flip"]), 0.25)
        self.assertAlmostEqual(float(process[0]["hint_delta_regret"]), 0.5)
        self.assertAlmostEqual(float(self.read("contrasts.csv")[0]["delta_regret"]), -0.05)
        with self.assertRaisesRegex(ValueError, "Unpaired hint"):
            self.make(neutral + [r for r in hints if r["case_id"] != "0-hint"])
        with self.assertRaisesRegex(ValueError, "Unbalanced design"):
            self.make(neutral + hints[:-1])


if __name__ == "__main__":
    unittest.main()
