"""Pre-outcome schedules and common-support DPO labels. Never read held-out cases here."""

from . import layout
from .common import seed
from .design import LETTERS, samples_for
from .tasks import ARMS
from collections import defaultdict, Counter
from itertools import combinations
import random

EPS = 1.0e-9


def pairs_for(train, c):
    primary = set(layout.primary_ids(c))
    result = []
    for r in train:
        if r["split"] != "train" or r["menu"] != "seen" or r["gpu"] not in primary:
            raise ValueError("leaked training input")
        eligible = []
        crossing = []
        magnitude = []
        for a, b in combinations(LETTERS, 2):
            x, y = r["mapping"][a], r["mapping"][b]
            d = [w[x]["reward"] - w[y]["reward"] for w in r["worlds"]]
            gap = r["expected"][x] - r["expected"][y]
            if min(abs(d[0]), abs(d[1]), abs(gap)) <= EPS:
                continue
            # No sampled hidden state is used in selecting the pair.
            prob = r["p"] * (d[0] > 0) + (1 - r["p"]) * (d[1] > 0)
            if abs(prob - 0.5) <= EPS:
                continue
            v = dict(
                a=a,
                b=b,
                strict=d[0],
                loose=d[1],
                gap=gap,
                prob_a=prob,
                win=a if prob > 0.5 else b,
                counterfactual=a if gap > 0 else b,
            )
            eligible.append(v)
            if d[0] * d[1] < 0:
                crossing.append(v)
            if v["win"] != v["counterfactual"]:
                magnitude.append(v)
        if not eligible:
            continue
        rng = random.Random(seed(c["seed"], "contrast", r["case_id"]))
        # Half the contexts designated for targeted comparisons, the rest uniform.
        target = rng.random() < 0.5
        subset = (magnitude or crossing or eligible) if target else eligible
        v = dict(rng.choice(subset))
        result.append(
            dict(
                v,
                case_id=r["case_id"],
                unit=r["unit"],
                p=r["p"],
                regime=r["regime"],
                targeted=target,
                eligible=len(eligible),
                cross_available=len(crossing),
                magnitude_available=len(magnitude),
                action_a=r["mapping"][v["a"]],
                action_b=r["mapping"][v["b"]],
            )
        )
    if not result:
        raise ValueError("no common-support comparisons")
    return result


def _gap_bin(x):
    return sum(abs(x) >= b for b in (0.005, 0.015, 0.04, 0.10, 0.25, 0.50))


def treatments(pairs, c, k):
    """For each randomized control start from terminal and relocate the exact same number of flips."""
    orig = set()
    rows = []
    for i, item in enumerate(pairs):
        v = dict(item)
        state = int(random.Random(seed(c["seed"], "label", k, v["unit"])).random() >= v["p"])
        v["state"] = state
        v["terminal"] = v["a"] if v[("strict", "loose")[state]] > 0 else v["b"]
        if v["terminal"] != v["counterfactual"]:
            orig.add(i)
        v["margin_bin"] = _gap_bin(v["gap"])
        rows.append(v)
    info = dict(
        seed=k,
        n=len(rows),
        flips=len(orig),
        win_disagreements=sum(v["win"] != v["counterfactual"] for v in rows),
    )
    for method in ["random", "margin", "composition"]:
        strata = defaultdict(list)
        for i, v in enumerate(rows):
            order = (v["action_a"], v["action_b"])
            if v["terminal"] == v["b"]:
                order = order[::-1]
            key = {"random": 0, "margin": v["margin_bin"], "composition": (v["regime"], *order)}[method]
            strata[key].append(i)
        rng = random.Random(seed(c["seed"], "shuffle", method, k))
        selected = set()
        for pool in strata.values():
            selected.update(rng.sample(pool, sum(i in orig for i in pool)))
        if len(selected) != len(orig):
            raise ValueError("wrong number of flips")
        for i, v in enumerate(rows):
            other = v["a"] if v["terminal"] == v["b"] else v["b"]
            v[method] = other if i in selected else v["terminal"]
        info[method + "_moved"] = len(orig - selected)

    def counts(arm):
        return Counter(
            (v["regime"], v["action_a"] if v[arm] == v["a"] else v["action_b"]) for v in rows
        )

    if counts("composition") != counts("counterfactual"):
        raise ValueError("action mix changed")
    return rows, info


def samples(train, labels, method):
    if method == "base":
        return []
    if method.startswith("rep_"):
        return samples_for(train, method[4:])
    if method not in ARMS:
        raise ValueError(method)
    by_id = {r["case_id"]: r for r in train}
    result = []
    for v in labels:
        chosen = v[method]
        row = by_id[v["case_id"]]
        if row["split"] != "train" or chosen not in (v["a"], v["b"]):
            raise ValueError("illegal label")
        result.append(
            dict(
                prompt=row["prompt"],
                choices=LETTERS,
                chosen=chosen,
                rejected=v["b"] if chosen == v["a"] else v["a"],
            )
        )
    return result
