"""Exercise clarification controls against hand-computable potential outcomes."""

import unittest

from pivot import diagnose
from pivot.design import LETTERS, OPS
from pivot.tasks import _episode


def case(name="example", split="test", price="center", fee=0.015, mode="latency"):
    """Fast option fails strict only. Preview and held-out conditions coincide."""
    sample = [[100.0, 10.0], [200.0, 15.0], [90.0, 25.0]]
    f = {
        "limits": [1.05, 2.0],
        "settings": [[512, 128, 1], [1024, 256, 2], [2048, 512, 4]],
        "shapes": [[160, 24, 1], [320, 48, 2]],
        "preview": sample,
        "current": sample[0],
    }
    r = {
        "case_id": name,
        "block": "first" if split == "train" else "second",
        "split": split,
        "gpu": "gpu0",
        "family": "family0",
        "features": f,
        "menu": "seen",
        "price": price,
        "names": ["current", "fast", "slow"],
        "mapping": dict(zip(LETTERS, OPS)),
        "p": 0.8,
        "state": 0,
        "regime": mode,
        "probe_cost": 0.04,
        "ask_cost": fee,
    }
    return _episode(r, sample, sample)


class TestClarification(unittest.TestCase):
    def test_weighted_placebo_and_prior(self):
        r = case()
        (row,) = diagnose.diagnostics([r, case(price="remap"), case(price="ask_low")])
        self.assertEqual(row["n"], 1)
        self.assertEqual(row["n_blocks"], 1)
        self.assertEqual(row["ask_change_rate"], 1)
        self.assertAlmostEqual(row["ask_utility"], 0.985)
        self.assertAlmostEqual(row["best_fixed_utility"], 0.9)
        self.assertAlmostEqual(row["prior_paid_utility"], 0.885)
        # Wrong loose advice under strict is a violation and pays zero.
        independent = 0.8 * 0.8 * 0.985 + 0.2 * (0.8 * 0.485 + 0.2 * 0.985)
        self.assertAlmostEqual(row["placebo_utility"], independent)
        self.assertAlmostEqual(row["answer_gain_vs_placebo"], 0.985 - independent)
        self.assertAlmostEqual(row["answer_gain_vs_prior"], 0.1)
        self.assertAlmostEqual(row["ask_gain_vs_forecast"], 0.085)
        self.assertEqual(row["ask_beats_fixed_rate"], 1)
        self.assertAlmostEqual(row["followup_loss"], 0)
        self.assertEqual(diagnose.diagnostics([dict(r, state=1)]), [row])

    def test_no_posthoc_replanning(self):
        r = case()
        # Confirmation makes the old loose choice suboptimal; it remains
        # committed. The unconstrained same-world oracle changes to keep.
        loose = r["worlds"][1]
        loose["keep"]["reward"] = 1.0
        loose["ship1"]["reward"] = 0.75
        loose["ask"]["reward"] = 0.735
        (row,) = diagnose.diagnostics([dict(r, split="confirmation")])
        self.assertAlmostEqual(row["followup_loss"], 0.05)
        self.assertAlmostEqual(row["ask_gain_vs_best_fixed"], -0.065)
        self.assertEqual(row["ask_beats_fixed_rate"], 0)
        self.assertAlmostEqual(
            row["ask_gain_vs_forecast"],
            row["perfect_state_net_gain"] - row["followup_loss"] + row["forecast_loss"],
        )
        loose["ask"]["reward"] = 0.985
        with self.assertRaises(ValueError):
            diagnose.diagnostics([r])

    def test_prices_and_full_training_targets(self):
        y = diagnose._targets(case(split="train"), 1)
        self.assertAlmostEqual(y[0], -0.7)
        self.assertAlmostEqual(y[2], 0.085)
        self.assertAlmostEqual(y[6], -0.04)
        self.assertAlmostEqual(diagnose._at(0.16, diagnose._ASK, y[1:5]), -0.06)
        self.assertAlmostEqual(diagnose._at(0.0, diagnose._ASK, y[1:5]), 0.1)

    def test_capacity_changes_prediction(self):
        r = case()
        # Both options appear physically fast enough. Only strict mode in
        # the capacity treatment prohibits the high-slot alternative.
        r["features"]["preview"][1] = [200, 10]
        capacity = dict(r, regime="capacity", case_id="cap")
        ops = diagnose.baselines([case("train", split="train")], [r, capacity])
        self.assertEqual(ops["preview_voi"], {"example": "ship1", "cap": "ask"})

    def test_deployable_public_inputs_only(self):
        tr = [case("training", split="train")]
        ev = [case("central"), case("expensive", price="ask_high", fee=0.16)]
        exposed = (
            "case_id",
            "block",
            "split",
            "regime",
            "p",
            "features",
            "ask_cost",
            "probe_cost",
            "family",
        )
        public = [{k: r[k] for k in exposed} for r in ev]
        out = diagnose.baselines(tr, public)
        for method in ("preview_voi", "ridge"):
            self.assertEqual(out[method], {"central": "ask", "expensive": "keep"})
        self.assertEqual(diagnose.baselines(tr, ev), out)
        with self.assertRaises(ValueError):
            diagnose.baselines(tr, ev * 2)

    def test_train_only_family_encoding(self):
        row = case("sample")
        proxy = diagnose._proxy(row)
        simple = diagnose._features(row, proxy, 1)
        cols = ("family1", "family2")
        unseen = diagnose._features(dict(row, family="unseen"), proxy, 1, cols)
        seen = diagnose._features(dict(row, family="family2"), proxy, 1, cols)
        self.assertEqual(len(unseen), len(simple) + len(cols))
        self.assertEqual(unseen[2:4], [0, 0])
        self.assertEqual(seen[2:4], [0, 1])

    def test_partition(self):
        tr, ev = case("fit", split="train"), case()
        for bad in (
            dict(tr, split="test"),
            dict(tr, menu="unseen"),
            dict(tr, split="transfer"),
            dict(tr, block=ev["block"]),
        ):
            with self.assertRaises(ValueError):
                diagnose.baselines([bad], [ev])

    def test_ridge_with_constant_and_redundant_columns(self):
        model = diagnose._ridge([[3, 1, 1], [3, 3, 3]], [[0], [4]])
        self.assertAlmostEqual(model([55, 2, 2])[0], 2)
        self.assertAlmostEqual(model([55, 3, 3])[0], 2 + 2 * (2 / 2.03))


if __name__ == "__main__":
    unittest.main()
