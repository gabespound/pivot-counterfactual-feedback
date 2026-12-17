"""Exercise all panels without packages, a browser, devices or network access."""

import itertools
import unittest
from xml.etree import ElementTree as ET

from pivot.dashboard import render


def fixture():
    models = ("0.5B", "1.5B")
    summary, effects, costs = [], [], []
    for split, regime, menu in itertools.product(
        ("test", "confirmation", "transfer"), ("latency", "capacity", "original"), ("seen", "unseen")
    ):
        if regime == "original" and menu == "unseen":
            continue
        scope = {"split": split, "regime": regime, "menu": menu}

        def add(name, size, estimate=-0.0321, scope=scope, **kw):
            row = dict(
                scope,
                id=name,
                metric="expected_regret",
                size=size,
                estimate=estimate,
                lo=estimate - 0.0178,
                hi=estimate + 0.0178,
                n_seeds=5,
                blocks=36,
                seed_min=estimate - 0.05,
                seed_max=estimate + 0.05,
                negative_blocks=20,
                negative_seeds=4,
                loo_min=estimate - 0.004,
                loo_max=estimate + 0.004,
                draws=5000,
            )
            effects.append(dict(row, **kw))

        rules = ("keep", "forecast", "ridge", "always_ask", "preview_voi", "probe1")
        if regime == "original":
            add("rep_counterfactual-rep_terminal", "0.5B", metric="regret")
        else:
            add("size_interaction", "both", 0.013)
        for size in (*models, "rule"):
            if regime == "original" and size == "1.5B":
                continue
            if size == "rule":
                names = rules
            elif regime == "original":
                names = ("rep_terminal", "rep_counterfactual")
            else:
                names = ("terminal", "counterfactual", "base", "composition", "random", "margin", "win")
                for j, method in enumerate(
                    ("terminal", "composition", "random", "margin", "win", *rules)
                ):
                    add("counterfactual-" + method, size, -0.0321 + j * 0.012)
                for metric in (
                    "regret",
                    "expected_regret_avg_ties",
                    "assignment_gain",
                    "ask_answer_gain",
                    "violation",
                ):
                    add("counterfactual-terminal", size, 0.01, metric=metric)
                if menu == "unseen":
                    for ident in (
                        "menu_interaction",
                        "counterfactual_unseen-seen",
                        "terminal_unseen-seen",
                    ):
                        add(ident, size, 0.025, menu="both")
                for action in ("ask", "probe"):
                    add("counterfactual-" + action + "_high-low", size, -0.015, metric=action)
                    add("counterfactual-" + action + "_high", size, -0.001, metric="adaptation_gain")
            for n, method in enumerate(names):
                row = dict(
                    scope,
                    size=size,
                    method=method,
                    n=144,
                    blocks=36,
                    seeds=5,
                    expected_regret=0.16 - n * 0.0321 if n < 3 else 0.115,
                    regret=0.125,
                    violation=0.035,
                    ask=0.49,
                    probe=0.05,
                    ship=0.26,
                    keep=0.20,
                    assignment_gain=n * 0.004,
                    ask_answer_gain=0.007,
                    remap_flip=0.14 if regime != "original" else None,
                    tie=0.03 if size != "rule" else None,
                )
                summary.append(row)
                if regime != "original":
                    for a, t in itertools.product((0.0, 0.015, 0.16), (0.0, 0.04, 0.16)):
                        costs.append(
                            dict(
                                row,
                                ask_cost=a,
                                probe_cost=t,
                                adaptation_gain=0.0 if (a, t) == (0.015, 0.04) else -0.005,
                            )
                        )
    flips = [
        {
            "seed": 101,
            "n": 2100,
            "flips": 300,
            "win_disagreements": 145,
            "random_moved": 275,
            "margin_moved": 261,
            "composition_moved": 190,
        }
    ]
    return summary, effects, costs, flips


class TestDashboard(unittest.TestCase):
    def test_synthetic_and_deterministic(self):
        args = fixture()
        text = render(*args, True)
        self.assertEqual(text, render(*args, True))
        self.assertIn("SIMULATED DATA", text)
        self.assertNotIn("SIMULATED DATA", render(*args, False))
        self.assertNotIn("<script", text)
        root = ET.fromstring(text.split(">", 1)[1])
        ids = {q.attrib["id"] for q in root.findall(".//section")}
        self.assertTrue(
            {"overall", "labels", "scale", "menus", "fees", "wins", "behavior", "tables"} <= ids
        )
        self.assertTrue(all(a.attrib["href"][1:] in ids for a in root.findall(".//a")))
        self.assertIn("−3.21", text)
        self.assertIn("Original · expected utility", text)
        self.assertIn("Held-out devices", text)

    def test_bad_data(self):
        rows, effects, costs, flips = fixture()
        with self.assertRaises(ValueError):
            render(rows, [], costs, flips, False)
        with self.assertRaises(ValueError):
            render(rows + [rows[0]], effects, costs, flips, False)
        rows.append(dict(rows[0], method='<img onload="oops"/>'))
        self.assertNotIn("<img", render(rows, effects, costs, flips, False))

    def test_weak_controls(self):
        rows, effects, costs, flips = fixture()
        flips[0].update(
            flips=0, random_moved=0, composition_moved=0, margin_moved=0, win_disagreements=0
        )
        text = render(rows, effects, costs, flips, False)
        self.assertIn("no relocated labels", text)
        self.assertIn("two targets are identical", text)
