"""Deployable tabular controls and separate two-state replay diagnostics.

The predictors take only public, rounded features. The diagnostic table, unlike
a policy, has access to the held-out potential outcomes. See docs/DIAGNOSE.md.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import fmean

_DIRECT = ("keep", "ship1", "ship2")
_ASK = (0.003, 0.015, 0.06, 0.20)
_TEST = (0.006, 0.04, 0.09, 0.20)


def _proxy(r):
    """If the rounded preview transferred exactly, what would each action earn?"""
    f, p = r["features"], r["p"]
    preview, settings = f["preview"], f["settings"]
    rates = [t / preview[0][0] for t, _ in preview]
    lat = [d / preview[0][1] for _, d in preview]
    slots = [q[2] for q in settings]
    strict_cap = [int(r["regime"] == "capacity" and s > slots[0]) for s in slots]
    u = [0.0, 0.0, 0.0]
    legal_p = [0.0, 0.0, 0.0]
    for state, w in enumerate((p, 1 - p)):
        legal = [
            int(
                preview[i][1] <= f["limits"][state] * preview[0][1]
                and (state == 1 or not strict_cap[i])
            )
            for i in range(3)
        ]
        best = max(a * b for a, b in zip(legal, rates))
        for i in range(3):
            u[i] += w * legal[i] * rates[i] / best
            legal_p[i] += w * legal[i]
    # Benchmarking follows a state-independent rule. Under this deterministic
    # proxy it leads to a known immediate choice plus a nonnegative charge.
    return rates, lat, slots, strict_cap, legal_p, u


def _features(r, proxy, j, families=()):
    """One row per alternative. Swapping the alternatives swaps the two rows."""
    rates, lat, slots, cap, prob, u = proxy
    f, p = r["features"], r["p"]
    preview, target = f["shapes"]
    t, d = f["current"]
    k = 3 - j
    # Current absolute values and ratios are visible to the language model.
    vec = [
        p,
        int(r["regime"] == "capacity"),
        *(int(r["family"] == category) for category in families),
        math.log2(t),
        math.log2(d),
        math.log2(preview[0]),
        math.log2(target[0]),
        preview[1],
        target[1],
        preview[2],
        target[2],
        math.log2(t / f["preview"][0][0]),
        math.log2(d / f["preview"][0][1]),
        math.log2(slots[0]),
        min(target[2], slots[0]),
        1 - u[0],
        max(u) - u[0],
        1 - max(u),
    ]
    for i in (j, k):
        # The last three features encode coarse occupancy and queueing changes
        # when the target burst differs from the preview burst.
        occ = min(target[2], slots[i]) / min(target[2], slots[0])
        before = min(preview[2], slots[i]) / min(preview[2], slots[0])
        vec.extend(
            [
                math.log2(rates[i]),
                math.log2(lat[i]),
                prob[i],
                rates[i] * prob[i],
                u[i] - u[0],
                max(u[i] - u[0], 0.0),
                int(rates[i] * prob[i] > 1.0),
                cap[i],
                p * cap[i],
                math.log2(f["settings"][i][0] / f["settings"][0][0]),
                math.log2(f["settings"][i][1] / f["settings"][0][1]),
                math.log2(slots[i]),
                math.log2(occ),
                math.log2(occ / before),
                math.ceil(target[2] / slots[i]) - math.ceil(target[2] / slots[0]),
            ]
        )
    return vec


def _paid(table, config, cost):
    """Reapply the utility floor exactly, including at zero and on violations."""
    return max(0.0, table[config] - cost)


def _tables(r):
    return [{r["names"][i]: w[op]["reward"] for i, op in enumerate(_DIRECT)} for w in r["worlds"]]


def _targets(r, j):
    """Full-information training only. Price has no effect on the follow-up."""
    out = [0.0] * (1 + len(_ASK) + len(_TEST))
    for w, tab, prob in zip(r["worlds"], _tables(r), (r["p"], 1 - r["p"])):
        rewards = [
            w[_DIRECT[j]]["reward"],
            *(_paid(tab, w["ask"]["picked"], c) for c in _ASK),
            *(_paid(tab, w["probe" + str(j)]["picked"], c) for c in _TEST),
        ]
        for i, value in enumerate(rewards):
            out[i] += prob * (value - w["keep"]["reward"])
    return out


def _ridge(xs, ys):
    """Standardized multi-output ridge with unpenalized intercept, fixed lambda."""
    n, d = len(xs), len(xs[0])
    mu = list(map(fmean, zip(*xs)))
    mean_out = list(map(fmean, zip(*ys)))
    invsd = []
    for vals, m in zip(zip(*xs), mu):
        sd = math.sqrt(fmean((v - m) ** 2 for v in vals))
        invsd.append(1 / sd if sd > 1e-9 else 0.0)

    def standardize(row):
        return [(v - m) * s for v, m, s in zip(row, mu, invsd)]

    xcols = list(zip(*(standardize(row) for row in xs)))
    ycols = [[v - m for v in col] for col, m in zip(zip(*ys), mean_out)]
    gram = [[0.0] * d for _ in range(d)]
    for i, col in enumerate(xcols):
        for j in range(i + 1):
            gram[i][j] = gram[j][i] = math.fsum(a * b for a, b in zip(col, xcols[j]))
        gram[i][i] += 0.03 * n
        gram[i].extend(math.fsum(a * b for a, b in zip(col, y)) for y in ycols)
    # Positive definite normal equations. Eliminate once for all nine targets.
    for i, pivot in enumerate(gram):
        scale = pivot[i]
        normalized = [v / scale for v in pivot]
        for j, row in enumerate(gram):
            if j != i:
                weight = row[i]
                gram[j] = [a - weight * b for a, b in zip(row, normalized)]
        gram[i] = normalized
    coefficients = list(zip(*(row[d:] for row in gram)))

    def predict(row):
        z = standardize(row)
        return [
            m + math.fsum(a * b for a, b in zip(z, coef)) for m, coef in zip(mean_out, coefficients)
        ]

    return predict


def _at(cost, grid, values):
    # Linear interpolation, including linear extrapolation from the first two
    # training prices for the zero-price condition.
    j = next((j for j in range(1, len(grid)) if grid[j] >= cost), len(grid) - 1)
    fraction = (cost - grid[j - 1]) / (grid[j] - grid[j - 1])
    return values[j - 1] + fraction * (values[j] - values[j - 1])


def baselines(train, evaluation):
    """Return two policy choices for each evaluation ID, with no label access there."""
    xs, ys, blocks, ids = [], [], set(), set()
    train = list(train)
    # Fit the vocabulary only on the training fold. An unseen model uses the reference.
    families = sorted({r["family"] for r in train})[1:]
    for r in train:
        if r["split"] != "train" or r["menu"] != "seen":
            raise ValueError("Nontraining row in ridge fit")
        if r["case_id"] in ids:
            raise ValueError("Duplicate training row")
        ids.add(r["case_id"])
        blocks.add(r["block"])
        proxy = _proxy(r)
        for j in (1, 2):
            xs.append(_features(r, proxy, j, families))
            ys.append(_targets(r, j))
    if not xs:
        raise ValueError("No training rows for ridge")
    predict = _ridge(xs, ys)
    preview_voi, ridge = {}, {}
    for r in evaluation:
        cid = r["case_id"]
        if r["split"] == "train" or r["block"] in blocks or cid in ids or cid in ridge:
            raise ValueError("Overlapping or duplicate evaluation records")
        proxy = _proxy(r)
        direct = dict(zip(_DIRECT, proxy[-1]))
        direct["ask"] = 1 - r["ask_cost"]
        preview_voi[cid] = max(direct, key=direct.get)
        estimates, ask = {"keep": 0.0}, []
        for j in (1, 2):
            pred = predict(_features(r, proxy, j, families))
            estimates[_DIRECT[j]] = pred[0]
            ask.append(_at(r["ask_cost"], _ASK, pred[1 : 1 + len(_ASK)]))
            estimates["probe" + str(j)] = _at(r["probe_cost"], _TEST, pred[1 + len(_ASK) :])
        estimates["ask"] = fmean(ask)
        ridge[cid] = max(estimates, key=estimates.get)
    return {"preview_voi": preview_voi, "ridge": ridge}


def _diagnose(r):
    """Replay the follow-up with truthful, uninformative, and absent answers."""
    p = (r["p"], 1 - r["p"])
    cost = r["ask_cost"]
    follow = [w["ask"]["picked"] for w in r["worlds"]]
    tables = _tables(r)
    prior = r["names"][_DIRECT.index(r["heuristic"])]
    truthful = no_info = placebo = prior_free = 0.0
    for z, (w, tab) in enumerate(zip(r["worlds"], tables)):
        actual = _paid(tab, follow[z], cost)
        if not math.isclose(w["ask"]["reward"], actual, abs_tol=1e-8):
            raise ValueError("Inconsistent ask utility")
        truthful += p[z] * actual
        no_info += p[z] * _paid(tab, prior, cost)
        prior_free += p[z] * tab[prior]
        # Independent answer with the correct marginal distribution, averaged
        # exactly over all four answer-by-world cells.
        placebo += p[z] * sum(p[k] * _paid(tab, follow[k], cost) for k in range(2))
    fixed = max(sum(w * t[name] for w, t in zip(p, tables)) for name in r["names"])
    return {
        "ask_change_rate": int(follow[0] != follow[1]),
        "ask_utility": truthful,
        "prior_paid_utility": no_info,
        "placebo_utility": placebo,
        "forecast_utility": prior_free,
        "best_fixed_utility": fixed,
        "answer_gain_vs_prior": truthful - no_info,
        "answer_gain_vs_placebo": truthful - placebo,
        "ask_gain_vs_forecast": truthful - prior_free,
        "ask_gain_vs_best_fixed": truthful - fixed,
        "ask_beats_fixed_rate": int(truthful > fixed + 1e-9),
        "perfect_state_net_gain": 1 - cost - fixed,
        "followup_loss": 1 - cost - truthful,
        "forecast_loss": fixed - prior_free,
    }


def diagnostics(evaluation):
    """Means per cell over center cases. Other prices and remaps are not replicates."""
    groups = defaultdict(list)
    for r in evaluation:
        if r["price"] == "center":
            key = (r["split"], r["menu"], r["regime"])
            groups[key].append(r)
    out = []
    for (split, menu, regime), rows in sorted(groups.items()):
        values = [_diagnose(row) for row in rows]
        out.append(
            dict(
                split=split,
                menu=menu,
                regime=regime,
                n=len(rows),
                n_blocks=len({r["block"] for r in rows}),
                **{k: fmean(v[k] for v in values) for k in values[0]},
            )
        )
    return out
