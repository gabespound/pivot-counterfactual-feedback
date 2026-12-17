"""Paired estimators. Blocks (never individual choices) and training draws stay paired."""

import csv, io, math, random
from collections import Counter, defaultdict
from itertools import combinations
from .common import seed
from .design import OPS, LETTERS
from .tasks import PRICES
from .treatments import EPS


def avg(values):
    return math.fsum(values) / len(values)


def table(rows):
    if not rows:
        raise ValueError("empty results table")
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for r in rows:
        if r.keys() != rows[0].keys():
            raise ValueError("inconsistent table schema")
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in r.items()})
    return buf.getvalue()


def _conflicts(r):
    # Find potential outcomes that distinguish the utility and win-probability targets.
    pairs = []
    for x, y in combinations(OPS, 2):
        a, b = [w[x]["reward"] - w[y]["reward"] for w in r["worlds"]]
        delta = r["expected"][x] - r["expected"][y]
        if min(abs(a), abs(b), abs(delta)) <= EPS:
            continue
        win = r["p"] * (a > 0) + (1 - r["p"]) * (b > 0)
        if abs(win - 0.5) > EPS and (win > 0.5) != (delta > 0):
            pairs.append((x, y) if delta > 0 else (y, x))
    return pairs


def _choice(r, scores):
    if len(scores) != 6 or any(not math.isfinite(t) for t in scores):
        raise ValueError("invalid prediction")
    best = max(scores)
    tied = [r["mapping"][a] for a, t in zip(LETTERS, scores) if t == best]
    # Preselected, independent of model and prices. Never select ties with reward.
    chosen = (
        tied[0]
        if len(tied) == 1 or r["regime"] == "original"
        else min(tied, key=lambda a: seed("tie", r["unit"], a))
    )
    return chosen, tied


def _support(r, op):
    return r["p"] * r["worlds"][0][op]["violation"] + (1 - r["p"]) * r["worlds"][1][op]["violation"]


def _means(rows, metrics):
    return {metric: avg([r[metric] for r in rows]) for metric in metrics}


FIELDS = (
    "expected_regret",
    "regret",
    "violation",
    "ask",
    "probe",
    "ship",
    "keep",
    "assignment_gain",
    "tie",
    "expected_regret_avg_ties",
    "sampled_violation",
    "fee",
    "ask_answer_gain",
    "shuffled_regret",
)
SWEEP = (
    "ask",
    "probe",
    "expected_regret",
    "adaptation_gain",
    "adaptation_headroom",
    "oracle_regret",
    "violation",
    "optimal_action",
    "switched",
)


# Units are (workload, physical GPU, menu, regime, first or second pass).
class Evaluation:
    def __init__(self, ev, new):
        self.ev = ev
        self.by_cell = defaultdict(list)
        self.sweeps = defaultdict(list)
        self.conflicts = {}
        self.blockdata = []
        self.price_rows = []
        self.ranks = []
        self.rates = []

        self.behavior = []
        self.obs = {r["case_id"]: r for r in ev}
        if len(self.obs) != len(ev):
            raise ValueError("duplicate evaluation case")
        for sample in (ev, new):
            groups = defaultdict(dict)
            for r in sample:
                if r["split"] == "train" or r["case_id"] not in self.obs:
                    raise ValueError("leaked or unknown prompt")
                if r["price"] in groups[r["group"]]:
                    raise ValueError("duplicate price")
                groups[r["group"]][r["price"]] = r
            cells = defaultdict(list)
            for twins in groups.values():
                if "center" not in twins:
                    raise ValueError("missing default price")
                r = twins["center"]
                part = (r["split"], r["regime"], r["menu"])
                if r["regime"] != "original":
                    if set(twins) not in ({"center", "remap"}, set(PRICES) | {"remap"}):
                        raise ValueError("unmatched prices")
                    if "ask_low" in twins:
                        self.sweeps[part].append(twins)
                if r["split"] != "confirmation":
                    self.conflicts[r["case_id"]] = _conflicts(r)
                cells[part, r["block"], r["gpu"]].append((r, twins.get("remap")))
            for (part, block, gpu), group in cells.items():
                mix = {op: avg([r["expected"][op] for r, _ in group]) for op in OPS}
                self.by_cell[part].append((block, gpu, group, mix))

    def add(self, size, method, k, output):
        if output.keys() != self.obs.keys():
            raise ValueError("incomplete score grid")
        learned = size != "rule"
        decisions = {}
        ties = {}
        if learned:
            for i, r in self.obs.items():
                decisions[i], ties[i] = _choice(r, output[i])
        else:
            decisions = output
            if not set(output.values()) <= set(OPS):
                raise ValueError("illegal action")
        for (split, regime, menu), cells in self.by_cell.items():
            key = dict(split=split, regime=regime, menu=menu, size=size, method=method, seed=k)
            bins = defaultdict(list)
            counts = Counter()
            pair_scores = []
            for block, gpu, group, mix in cells:
                for r, twin in group:
                    i = r["case_id"]
                    op = decisions[i]
                    cand = ties[i] if learned else [op]
                    a = r["expected"][op]
                    w = r["worlds"][r["state"]][op]
                    flip = 0 if twin is None else int(op != decisions[twin["case_id"]])
                    # Remove information at ask time by using the prior-only preview forecast.
                    uninform = avg_ask_no_info(r) if op == "ask" else a
                    bins[block].append(
                        dict(
                            expected_regret=1 - a,
                            regret=1 - w["reward"],
                            violation=_support(r, op),
                            ask=int(op == "ask"),
                            probe=int(op.startswith("probe")),
                            ship=int(op.startswith("ship")),
                            keep=int(op == "keep"),
                            assignment_gain=a - mix[op],
                            remap_flip=flip,
                            tie=int(len(cand) > 1),
                            expected_regret_avg_ties=1 - avg([r["expected"][o] for o in cand]),
                            sampled_violation=int(w["violation"]),
                            fee=w["cost"],
                            ask_answer_gain=a - uninform,
                            shuffled_regret=1 - mix[op],
                        )
                    )
                    counts[op] += 1
                    counts[next(t for t in LETTERS if r["mapping"][t] == op)] += 1
                    if learned and split != "confirmation" and self.conflicts[i]:
                        s = {r["mapping"][a]: v for a, v in zip(LETTERS, output[i])}
                        for x, y in self.conflicts[i]:
                            pair_scores.append(
                                (
                                    block,
                                    1.0 if s[x] > s[y] else 0.5 if s[x] == s[y] else 0.0,
                                    s[x] == s[y],
                                )
                            )
            for block, vals in bins.items():
                self.blockdata.append(
                    dict(key, block=block, n=len(vals), **_means(vals, (*FIELDS, "remap_flip")))
                )
            self.behavior.append(dict(key, **{q: counts[q] for q in [*OPS, *LETTERS]}))
            if learned and split != "confirmation":
                self.ranks.append(
                    dict(
                        key,
                        informative_blocks=len({b for b, _, _ in pair_scores}),
                        conflicting_pairs=len(pair_scores),
                        fraction_agree_utility=avg([t for _, t, _ in pair_scores])
                        if pair_scores
                        else None,
                        ties=sum(t for _, _, t in pair_scores),
                    )
                )
        for (split, regime, menu), groups in self.sweeps.items():
            key = dict(split=split, regime=regime, menu=menu, size=size, method=method, seed=k)
            points = defaultdict(list)
            for ts in groups:
                frozen = decisions[ts["center"]["case_id"]]
                for name in PRICES:
                    r = ts[name]
                    op = decisions[r["case_id"]]
                    a = r["expected"][op]
                    points[name, r["block"], r["ask_cost"], r["probe_cost"]].append(
                        dict(
                            ask=int(op == "ask"),
                            probe=int(op.startswith("probe")),
                            expected_regret=1 - a,
                            adaptation_gain=a - r["expected"][frozen],
                            adaptation_headroom=max(r["expected"].values()) - r["expected"][frozen],
                            oracle_regret=1 - max(r["expected"].values()),
                            violation=_support(r, op),
                            optimal_action=int(a >= max(r["expected"].values()) - 1e-9),
                            switched=int(op != frozen),
                        )
                    )
            for family in ("ask", "probe"):
                use = lambda op: op.startswith(family)
                low, high = family + "_low", family + "_high"
                by = defaultdict(Counter)
                for ts in groups:
                    ops = [decisions[ts[p]["case_id"]] for p in (low, "center", high)]
                    before, mid, after = map(use, ops)
                    group = by[ts["center"]["block"]]
                    group.update(
                        n=1,
                        nonmonotone=int(before < mid or mid < after),
                        dropped=int(before and not after),
                        added=int(after and not before),
                        changed=int(ops[0] != ops[2]),
                    )
                    for p, j in [(low, 0), (high, 2)]:
                        d = ts[p]["expected"][ops[j]] - ts[p]["expected"][ops[1]]
                        group[p + "_helped"] += int(d > 1e-9)
                        group[p + "_hurt"] += int(d < -1e-9)
                for blk, cnt in by.items():
                    self.rates.append(
                        dict(
                            key,
                            block=blk,
                            family=family,
                            n=cnt["n"],
                            nonmonotone=cnt["nonmonotone"],
                            dropped=cnt["dropped"],
                            added=cnt["added"],
                            changed=cnt["changed"],
                            low_helped=cnt[low + "_helped"],
                            low_hurt=cnt[low + "_hurt"],
                            high_helped=cnt[high + "_helped"],
                            high_hurt=cnt[high + "_hurt"],
                        )
                    )
            for (name, block, ap, bp), vals in points.items():
                self.price_rows.append(
                    dict(
                        key,
                        block=block,
                        price=name,
                        ask_cost=ap,
                        probe_cost=bp,
                        n=len(vals),
                        **_means(vals, SWEEP),
                    )
                )
        return decisions


def avg_ask_no_info(r):
    x, y = [max(0.0, w[r["heuristic"]]["reward"] - r["ask_cost"]) for w in r["worlds"]]
    return r["p"] * x + (1 - r["p"]) * y


def grouped(rows, keys):
    index = defaultdict(list)
    for row in rows:
        index[tuple(row[k] for k in keys)].append(row)
    return index


def collapse(rows, cost=False):
    keys = ["split", "regime", "menu", "size", "method"]
    if cost:
        keys += ["price", "ask_cost", "probe_cost"]
    out = []
    for key, vals in sorted(grouped(rows, keys).items()):
        blocks = len({r["block"] for r in vals})
        seeds = len({r["seed"] for r in vals})
        if (
            len(vals) != seeds * blocks
            or len({r["n"] for r in vals}) != 1
            or len({(r["block"], r["seed"]) for r in vals}) != len(vals)
        ):
            raise ValueError("incomplete/unbalanced blocks")
        row = dict(zip(keys, key))
        row.update(
            n=blocks * vals[0]["n"],
            seeds=seeds,
            blocks=blocks,
            **_means(vals, SWEEP if cost else (*FIELDS, "remap_flip")),
        )
        if not cost:
            if row["regime"] == "original":
                row["remap_flip"] = None
            if row["size"] == "rule":
                row["tie"] = None
        out.append(row)
    return out


def _q(seq, p):
    t = (len(seq) - 1) * p
    i = int(t)
    return seq[i] + (t - i) * (seq[math.ceil(t)] - seq[i])


def contrasts(stats, c):
    # Compute all interactions on paired seed x block grids, then bootstrap the differences.
    index = grouped(stats.blockdata, ["split", "regime", "menu", "size", "method"])
    rows = []
    draws = {}

    def compare(id_, scope, metric, parts):
        split, regime, menu, size = scope
        primary = (split, regime, menu, size, id_, metric) == (
            "test",
            "capacity",
            "unseen",
            "1.5B",
            "counterfactual-terminal",
            "expected_regret",
        )
        grids = [{(r["seed"], r["block"]): r[metric] for r in grid} for _, grid in parts]
        keys = sorted(grids[0])
        ks = sorted({k for k, _ in keys})
        bs = sorted({b for _, b in keys})
        if (
            len(keys) != len(ks) * len(bs)
            or len(bs) < 2
            or any(len(g) != len(rows) for g, (_, rows) in zip(grids, parts))
        ):
            raise ValueError("incomplete contrast")
        for g in grids:
            if g.keys() != grids[0].keys() and set(g) != {(0, b) for b in bs}:
                raise ValueError("unpaired estimates")
        delta = {
            (k, b): math.fsum(
                m * g[(k, b) if (k, b) in g else (0, b)] for (m, _), g in zip(parts, grids)
            )
            for k, b in keys
        }
        byseed = [avg([delta[k, b] for b in bs]) for k in ks]
        byblock = [avg([delta[k, b] for k in ks]) for b in bs]
        point = avg(byblock)
        reps = c["bootstrap"] if primary else min(1000, c["bootstrap"])
        if (len(bs), reps) not in draws:
            rng = random.Random(seed(c["seed"], "blocks", len(bs)))
            draws[len(bs), reps] = [rng.choices(range(len(bs)), k=len(bs)) for t in range(reps)]
        dist = sorted(math.fsum(byblock[i] for i in d) / len(bs) for d in draws[len(bs), reps])
        # Paired crossed sensitivity analysis. Each bootstrap draw resamples entire
        # training runs and workload blocks independently, then takes the Cartesian product.
        crossed_lo = crossed_hi = None
        if split == "test" and regime == "capacity" and len(ks) > 1:
            rng = random.Random(seed(c["seed"], "paired-training-draws", len(ks)))
            mat = [[delta[k, b] for b in bs] for k in ks]
            crossed = []
            for d in draws[len(bs), reps]:
                selected = rng.choices(mat, k=len(ks))
                crossed.append(math.fsum(row[j] for row in selected for j in d) / (len(ks) * len(bs)))
            crossed.sort()
            crossed_lo, crossed_hi = _q(crossed, 0.025), _q(crossed, 0.975)
        loo = [(point * len(bs) - x) / (len(bs) - 1) for x in byblock]
        rows.append(
            dict(
                id=id_,
                split=split,
                regime=regime,
                menu=menu,
                size=size,
                metric=metric,
                primary=primary,
                estimate=point,
                lo=_q(dist, 0.025),
                hi=_q(dist, 0.975),
                crossed_lo=crossed_lo,
                crossed_hi=crossed_hi,
                n_seeds=len(ks),
                blocks=len(bs),
                seed_min=min(byseed),
                seed_max=max(byseed),
                negative_seeds=sum(x < 0 for x in byseed),
                negative_blocks=sum(x < 0 for x in byblock),
                loo_min=min(loo),
                loo_max=max(loo),
                draws=reps,
            )
        )

    for key, data in sorted(index.items()):
        sp, rg, m, sz, method = key
        if method == "rep_counterfactual":
            for met in ("regret", "expected_regret", "assignment_gain"):
                compare(
                    "rep_counterfactual-rep_terminal",
                    key[:-1],
                    met,
                    [(1, data), (-1, index[sp, rg, m, sz, "rep_terminal"])],
                )
        if method != "counterfactual":
            continue

        def diff(s, mn, sign):
            return [
                (sign, index[sp, rg, mn, s, "counterfactual"]),
                (-sign, index[sp, rg, mn, s, "terminal"]),
            ]

        for other in (
            "terminal",
            "random",
            "margin",
            "composition",
            "win",
            "forecast",
            "always_ask",
            "ridge",
            "preview_voi",
            "keep",
        ):
            dest = sz if other in ("terminal", "random", "margin", "composition", "win") else "rule"
            for metric in (
                (
                    "expected_regret",
                    "assignment_gain",
                    "regret",
                    "violation",
                    "expected_regret_avg_ties",
                    "ask_answer_gain",
                )
                if other == "terminal"
                else ("expected_regret",)
            ):
                compare(
                    "counterfactual-" + other,
                    key[:-1],
                    metric,
                    [(1, data), (-1, index[sp, rg, m, dest, other])],
                )
        if sz == "1.5B":
            compare(
                "size_interaction",
                (sp, rg, m, "both"),
                "expected_regret",
                diff(sz, m, 1) + diff("0.5B", m, -1),
            )
        if m == "unseen":
            compare(
                "menu_interaction",
                (sp, rg, "both", sz),
                "expected_regret",
                diff(sz, m, 1) + diff(sz, "seen", -1),
            )
            for met in ["counterfactual", "terminal"]:
                compare(
                    met + "_unseen-seen",
                    (sp, rg, "both", sz),
                    "expected_regret",
                    [(1, index[sp, rg, m, sz, met]), (-1, index[sp, rg, "seen", sz, met])],
                )
    for sp, rg, m, sz, method in sorted(index):
        if m != "unseen" or not method.startswith("reverse_"):
            continue
        arm = method[8:]
        # Average the two directions of transfer. A-trained on B minus B-trained on B,
        # plus B-trained on A minus A-trained on A. Each menu evaluated in both roles.
        compare(
            arm + "_crossover",
            (sp, rg, "both", sz),
            "expected_regret",
            [
                (0.5, index[sp, rg, "unseen", sz, arm]),
                (-0.5, index[sp, rg, "unseen", sz, method]),
                (0.5, index[sp, rg, "seen", sz, method]),
                (-0.5, index[sp, rg, "seen", sz, arm]),
            ],
        )
    fee_groups = grouped(stats.price_rows, ["split", "regime", "menu", "size", "method", "price"])
    for key, data in sorted(fee_groups.items()):
        sp, rg, m, sz, method, price = key
        if method not in ("counterfactual", "terminal", "win") or price != "center":
            continue

        def noncenter(which):
            group = grouped(
                [r for p in PRICES[1:] for r in fee_groups[sp, rg, m, sz, which, p]], ["block", "seed"]
            )
            if any(len(v) != 8 or len({r["price"] for r in v}) != 8 for v in group.values()):
                raise ValueError("unpaired cost sweep")
            return [
                dict(block=b, seed=k, adaptation_gain=avg([r["adaptation_gain"] for r in v]))
                for (b, k), v in group.items()
            ]

        changing = noncenter(method)
        compare(method + "-price_adaptation", key[:-2], "adaptation_gain", [(1, changing)])
        if method == "counterfactual":
            compare(
                "price_interaction",
                key[:-2],
                "adaptation_gain",
                [(1, changing), (-1, noncenter("terminal"))],
            )
        by = {(price,): fee_groups[(*key[:-1], price)] for price in PRICES}
        for op in ("ask", "probe"):
            low = by[op + "_low",]
            high = by[op + "_high",]
            compare(method + "-" + op + "_high-low", key[:-2], op, [(1, high), (-1, low)])
            compare(method + "-" + op + "_high", key[:-2], "adaptation_gain", [(1, high)])
    if sum(r["primary"] for r in rows) != 1:
        raise ValueError("missing primary")
    return rows


def analyze(stats, c):
    summary = collapse(stats.blockdata)
    costs = collapse(stats.price_rows, True)
    return summary, contrasts(stats, c), costs
