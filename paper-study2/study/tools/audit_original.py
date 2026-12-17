"""Independent PIVOT v1 reanalysis using the Python 3.10+ standard library.

Run on one or both original measured bundles. No extraction or imports from
either subject project. The checks verify archive consistency, not authenticity.
Only an analysis of already fitted models. Never retrains or selects policies.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile

OPS = ("keep", "ship1", "ship2", "probe1", "probe2", "ask")
LETTERS = "ABCDEF"
CF, TERM = "counterfactual", "terminal"
ARMS = [CF, TERM, "bandit"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(a, b):
    check(
        math.isclose(a, float(b), rel_tol=1e-10, abs_tol=1e-12),
        f"reconstruction mismatch {a} vs {b}",
    )


def verify(z):
    names = z.namelist()
    spec = [line.split("  ", 1) for line in z.read("SHA256SUMS").decode().splitlines()]
    check(len(set(names)) == len(names) == len(spec) + 1, "duplicate or missing member")
    check(set(names) == {k for _, k in spec} | {"SHA256SUMS"}, "file list mismatch")
    for sha, name in spec:
        check(hashlib.sha256(z.read(name)).hexdigest() == sha, f"checksum mismatch {name}")


def grouped(z, path):
    with z.open(path) as f:
        for line in f:
            yield json.loads(line)


def cohorts(config, manifest, cases):
    """Map archived device IDs to display ordinals and validate transfer isolation."""
    primary = {r["gpu"] for r in cases if r["split"] == "test"}
    transfer = {r["gpu"] for r in cases if r["split"] == "transfer"}
    train = {r["gpu"] for r in cases if r["split"] == "train"}
    check(primary and train == primary and not primary & transfer, "invalid evaluation split")
    ids = list(dict.fromkeys(r["gpu"] for r in cases))
    check(set(ids) == primary | transfer, "unassigned measurement device")
    if "devices" in config:
        layout = config["devices"]
        expected = {g["id"]: g["role"] for g in layout}
        actual = {g: "primary" if g in primary else "transfer" for g in ids}
        check(len(expected) == len(layout) and expected == actual, "device roles differ")
    else:
        observed = [g["id"] for host in manifest["machines"].values()
                    for g in host.get("gpus", [])]
        check(set(observed) == set(ids) and len(observed) == len(ids), "inventory mismatch")
    labels = {g: f"device{i}" for i, g in enumerate(ids, start=1)}
    return labels, {g: labels[g] for g in primary}, transfer


def measurements(rows, config, devices, confirm=False):
    """Recompute the raw grid and summaries used in all six actions."""
    n_pre = config["probe_reps"]
    reps = config["repeats"] - (n_pre if confirm else 0)
    workload = {
        f"{b['name']}-{w}": b[w]
        for b in config["blocks"]
        if not confirm or b["split"] == "test"
        for w in (["target"] if confirm else ["preview", "target"])
    }
    todo = {
        (g, c["name"], w, i)
        for g in devices
        for c in config["configs"]
        for w in workload
        for i in range(reps)
    }
    size = len(todo)
    data = defaultdict(list)
    h = {}
    outliers = []
    max_spread = 0.0
    for w in rows:
        g, c, task, rep = (w[k] for k in ["gpu", "config", "workload", "rep"])
        check(not w.get("simulated"), "simulated data")
        todo.remove((g, c, task, rep))
        block, mode = task.rsplit("-", 1)
        if mode == "target" and not confirm and rep < n_pre:
            mode = "probe"
        pt, tok, conc = workload[task]
        req = w["requests"]
        spread = max(q["offset_ms"] for q in req)
        max_spread = max(max_spread, spread)
        if spread > 5:
            outliers.append({"gpu": devices[g], "config": c, "task": task, "rep": rep, "spread_ms": spread})
        check(sorted(q["client"] for q in req) == list(range(conc)), "request mismatch")
        for q in req:
            key = (task, rep, q["client"])
            check(h.setdefault(key, q["prompt_sha256"]) == q["prompt_sha256"], "prompt mismatch")
            check((q["prompt_tokens"], q["generated_tokens"]) == (pt, tok), "token mismatch")
            check(q["timings"]["cache_n"] == 0, "cache reuse")
        dur = max(q["offset_ms"] + q["latency_ms"] for q in req) / 1000
        rate = tok * conc / dur
        ttft = max(q["ttft_ms"] for q in req)
        close(dur, w["wall_s"])
        close(rate, w["throughput"])
        close(ttft, w["ttft_ms"])
        data[g, block, mode, c].append((w["throughput"], ttft))
    check(not todo, "incomplete measurement grid")
    return (
        {k: tuple(median(field) for field in zip(*points)) for k, points in data.items()},
        size,
        {"max_ms": max_spread, "over_5ms": outliers},
    )


def drift(original, second):
    """Absolute relative differences on the same GPU by configuration by test target."""
    summary = {}
    for j, field in enumerate(["throughput", "ttft_ms"]):
        changes = [abs(second[k][j] / original[k][j] - 1) for k in second]
        summary[field] = {
            "cells": len(changes),
            "median": median(changes),
            "over_10pct": sum(x > 0.1 for x in changes),
        }
    return summary


def reconstruct(case, config, table, confirm):
    """Recover the action mapping before scoring, then freeze it for confirmation."""
    names = case["names"]
    block = case["block"]
    gpu = case["gpu"]
    p = case["p"]
    limits = config["limits"]

    def lookup(data, kind):
        return [data[gpu, block, kind, n] for n in names]

    preview = lookup(table, "preview")
    probe = lookup(table, "probe")
    audit = lookup(table, "target")

    def best(values, prob, options):
        def criterion(j):
            t, l = values[j]
            f = l / values[0][1]
            return (t / values[0][0]) * (prob * (f <= limits[0]) + (1 - prob) * (f <= limits[1]))

        return max(options, key=criterion)

    forecast = OPS[best(preview, p, range(3))]
    check(case["heuristic"] == forecast, "forecast mismatch")
    index = [0, 1, 2, best(probe, p, [0, 1]), best(probe, p, [0, 2])]
    worlds = []
    for s, lim in enumerate(limits):
        idx = index + [best(preview, 1 - s, range(3))]
        obs = lookup(confirm, "target") if confirm is not None else audit
        cap = lim * obs[0][1]
        peak = max(t for t, l in obs if l <= cap)
        out = {}
        for action, j in zip(OPS, idx):
            t, l = obs[j]
            violation = l > cap
            price = (
                config["ask_cost"]
                if action == "ask"
                else config["probe_cost"]
                if action.startswith("probe")
                else 0
            )
            u = max(0, (0 if violation else t / peak) - price)
            old = case["worlds"][s][action]
            check(old["picked"] == names[j], "deployment mismatch")
            close(price, old["cost"])
            if confirm is None:
                check(old["violation"] == violation, "violation mismatch")
                close(old["reward"], u)
            out[action] = (u, violation, j)
        worlds.append(out)
    expected = {a: p * worlds[0][a][0] + (1 - p) * worlds[1][a][0] for a in OPS}
    if confirm is None:
        for a in OPS:
            close(expected[a], case["expected"][a])
    return worlds, expected


def labels(tr, config, table):
    stats = Counter(training_cases=len(tr), matched_pairs=0, changed_labels=0)
    moves, by_block, exact = Counter(), Counter(), Counter()
    for r in tr:
        worlds, expect = reconstruct(r, config, table, None)
        a, b = (r["mapping"][k] for k in r["pair"])
        d = [w[a][0] - w[b][0] for w in worlds]
        terminal = d[r["state"]]
        cf = expect[a] - expect[b]
        if min(abs(terminal), abs(cf)) < 1e-9:
            continue
        stats["matched_pairs"] += 1
        if d[0] * d[1] < 0:
            stats["opposite_rankings"] += 1
            if r["p"] == 0.5:
                stats["opposite_rankings_equal_prior"] += 1
            elif d[int(r["p"] < 0.5)] * cf < 0:
                stats["opposite_rankings_majority_disagrees_with_cf"] += 1
        if cf * terminal < 0:
            stats["changed_labels"] += 1
            if terminal < 0:
                a, b = b, a
            moves[a.rstrip("12") + " -> " + b.rstrip("12")] += 1
            exact[a + " -> " + b] += 1
            by_block[r["block"]] += 1
    return dict(
        **stats, terminal_to_cf=dict(moves), detailed=dict(exact), changes_per_block=dict(by_block)
    )


def critic(catalog, votes):
    counts = defaultdict(Counter)
    ids = set()
    for v in votes:
        r = catalog[v["case_id"]]
        check(r["case_id"] not in ids, "duplicated vote")
        ids.add(r["case_id"])
        ab = r["pair"]
        output = "XY"[ab.index(v["pair_ab"])] + "XY"[ab[::-1].index(v["pair_ba"])]
        counts["all"][output] += 1
        counts[r["split"] + "_" + r["kind"]][output] += 1
    check(ids == catalog.keys(), "missing votes")
    return counts


def quant(values, p):
    index = p * (len(values) - 1)
    lower = int(index)
    return values[lower] + (index - lower) * (values[lower + 1] - values[lower])


def contrast(paired, config):
    """Paired resampling of complete workload blocks, only as sensitivity."""
    d = [fmean(paired[b]) for b in sorted(paired)]
    n = len(d)
    rng = random.Random(config["seed"])
    draws = sorted(fmean(d[rng.randrange(n)] for _ in d) for _ in range(config["bootstrap"]))

    return {
        "delta": fmean(d),
        "block_range95": [quant(draws, 0.025), quant(draws, 0.975)],
        "lower_blocks": sum(x < 0 for x in d),
        "nblocks": n,
        "omit_one": [(sum(d) - max(d)) / (n - 1), (sum(d) - min(d)) / (n - 1)],
    }


def decompose(rows, obs, per_block, counts, config):
    """Each draw re-estimates both marginal actions and all-case action risks."""
    blocks = sorted(per_block)
    cells = len(rows) // len(blocks)
    costs = defaultdict(Counter)
    for r, w in zip(rows, obs):
        for a in OPS:
            costs[r["block"]][a] += (1 - w[a][0]) / cells
    paired = {b: fmean(per_block[b]) for b in blocks}
    freq = {b: {a: counts[b][a] / (cells * len(config["seeds"])) for a in OPS} for b in blocks}

    def eval_mix(bs):
        shift = sum(fmean(freq[b][a] for b in bs) * fmean(costs[b][a] for b in bs) for a in OPS)
        return shift, fmean(paired[b] for b in bs) - shift

    rng = random.Random(config["seed"])
    draws = [eval_mix([rng.choice(blocks) for _ in blocks]) for _ in range(config["bootstrap"])]
    estimates = []
    for j, point in enumerate(eval_mix(blocks)):
        dist = sorted(pair[j] for pair in draws)

        loo = [eval_mix([b for b in blocks if b != k])[j] for k in blocks]
        estimates.append(
            {
                "delta": point,
                "block_range95": [quant(dist, 0.025), quant(dist, 0.975)],
                "omit_one": [min(loo), max(loo)],
            }
        )
    return estimates


def summarize(rows, config, table, confirm, logits, reported):
    seeds = config["seeds"]
    n = len(rows)
    blocks = Counter(r["block"] for r in rows)
    check(
        len(set(blocks.values())) == 1 and set(blocks) == {b["name"] for b in config["blocks"] if b["split"] == "test"},
        "require balanced PIVOT v1 blocks",
    )
    states = [reconstruct(r, config, table, confirm) for r in rows]
    obs = [w[r["state"]] for r, (w, _) in zip(rows, states)]
    fixed = {a: fmean(1 - w[a][0] for w in obs) for a in OPS}
    fees = config["ask_cost"]
    forecast = [1 - w[r["heuristic"]][0] for w, r in zip(obs, rows)]
    paid = [min(1, u + fees) for u in forecast]
    sense = Counter()
    for r, (w, e) in zip(rows, states):
        sense["ask_deployment_changes_with_limit"] += w[0]["ask"][2] != w[1]["ask"][2]
        m = w[r["state"]]
        sense["ask_deployment_differs_from_forecast"] += m["ask"][2] != m[r["heuristic"]][2]
        sense["ask_beats_best_fixed_deployment_ex_post_in_expectation"] += (
            e["ask"] > max(e[a] for a in OPS[:3]) + 1e-9
        )
    summary = dict(
        cases=n,
        always_regret=fixed,
        forecast_regret=fmean(forecast),
        forecast_plus_ask_fee_regret=fmean(paid),
        **sense,
    )
    per_block = defaultdict(list)
    counts_by_op = defaultdict(Counter)
    perm_block = defaultdict(list)
    by_seed = {}
    all_arms = defaultdict(list)
    for seed in seeds:
        metrics = {}
        output = {}
        for arm in ARMS:
            groups = Counter()
            letters = Counter()
            hist = Counter()
            reg, viol, naive, ties, flip, switch, tie_avg = [], [], [], [], [], [], []
            for r, w, fee in zip(rows, obs, paid):
                values = logits[arm, seed][r["case_id"]]
                maxima = [symbol for symbol in LETTERS if values[symbol] == max(values.values())]
                ties.append(len(maxima) > 1)
                tie_avg.append(fmean(1 - w[r["mapping"][symbol]][0] for symbol in maxima))
                letter = max(LETTERS, key=values.get)
                op = r["mapping"][letter]
                twin = logits[arm, seed][r["case_id"] + "-hint"]
                flip.append(letter != max(LETTERS, key=twin.get))
                if arm in [CF, TERM]:
                    counts_by_op[r["block"]][op] += 1 if arm == CF else -1
                groups[op.rstrip("12")] += 1
                hist[op] += 1
                letters[letter] += 1
                reg.append(1 - w[op][0])
                viol.append(w[op][1])
                naive.append(fee if op == "ask" else reg[-1])
                switch.append(op == "ask" and w[op][2] != w[r["heuristic"]][2])
            # Exact expected regret after reassigning actions to cases uniformly.
            mix = sum(hist[a] * fixed[a] for a in OPS) / n
            metrics[arm] = {
                "regret": fmean(reg),
                "violation": fmean(viol),
                "reassigned_regret": mix,
                "paid_forecast_in_place_of_ask": fmean(naive),
                "uniform_argmax_ties_regret": fmean(tie_avg),
                "ask_deviates_from_forecast": sum(switch),
                "argmax_ties": sum(ties),
                "actions": dict(groups),
                "letters": dict(letters),
                "hint_flip_rate": fmean(flip),
            }
            output[arm] = (reg, naive)
            all_arms[arm].append(metrics[arm])
        by_seed[str(seed)] = metrics
        for j, target in enumerate((per_block, perm_block)):
            for r, x, y in zip(rows, output[CF][j], output[TERM][j]):
                target[r["block"]].append(x - y)
        metrics["delta"] = metrics[CF]["regret"] - metrics[TERM]["regret"]
    measured = contrast(per_block, config)
    mix, extra = decompose(rows, obs, per_block, counts_by_op, config)
    close(
        mix["delta"],
        fmean(
            by_seed[str(s)][CF]["reassigned_regret"] - by_seed[str(s)][TERM]["reassigned_regret"]
            for s in seeds
        ),
    )
    naive = contrast(perm_block, config)
    close(measured["delta"], reported["delta_regret"])
    for endpoint, suffix in zip(measured["block_range95"], ("_lo", "_hi")):
        close(endpoint, reported["delta_regret" + suffix])
    check(
        int(reported["n_cases"]) == n and int(reported["n_seeds"]) == len(seeds),
        "unexpected sample size",
    )
    close(
        fmean(v["violation"] for v in all_arms[CF]) - fmean(v["violation"] for v in all_arms[TERM]),
        reported["delta_violation"],
    )

    def combine(arms):
        return {
            k: fmean(m[k] for m in arms)
            for k in (
                "regret",
                "violation",
                "reassigned_regret",
                "paid_forecast_in_place_of_ask",
                "hint_flip_rate",
                "uniform_argmax_ties_regret",
            )
        } | {
            "argmax_ties": sum(m["argmax_ties"] for m in arms),
            "ask_deviates_from_forecast": sum(m["ask_deviates_from_forecast"] for m in arms),
            "rates": {
                a: sum(m["actions"].get(a, 0) for m in arms) / (n * len(arms))
                for a in ["ask", "probe", "ship", "keep"]
            },
        }

    return dict(
        **summary,
        trained={a: combine(m) for a, m in all_arms.items()},
        cf_minus_terminal=measured,
        cf_minus_terminal_reassigned=mix,
        cf_minus_terminal_paid_forecast=naive,
        net_minus_reassigned=extra,
        seed_results=by_seed,
    )


def audit(path):
    with ZipFile(path) as z:
        verify(z)
        manifests = [k for k in z.namelist() if k.endswith("/manifest.json")]
        check(len(manifests) == 1, "missing or ambiguous run")
        base = manifests[0].removesuffix("manifest.json")

        def data(k):
            return json.loads(z.read(base + k + ".json"))

        def records(k):
            return grouped(z, base + k + ".jsonl")

        def csv_table(k):
            return list(csv.DictReader(io.StringIO(z.read(base + k + ".csv").decode())))

        manifest = data("manifest")
        check(not manifest["simulated"], "refuse synthetic demo")
        config = data("config")
        cases = list(records("cases"))
        devices, primary, transfer = cohorts(config, manifest, cases)
        table, n, w_time = measurements(records("waves"), config, devices)
        confirm, n_confirm, c_time = measurements(records("confirm"), config, primary, True)
        catalog = {r["case_id"]: r for r in cases}
        check(len(catalog) == len(cases), "duplicate case")
        training = [r for r in cases if r["split"] == "train"]
        logits = {}
        for method in ARMS:
            for seed in config["seeds"]:
                preds = list(records(f"fits/{method}/{seed}/predictions"))
                named = {r["case_id"]: r["logits"] for r in preds}
                check(
                    len(named) == len(preds)
                    and set(named) == {r["case_id"] for r in cases if r["split"] != "train"},
                    "prediction coverage",
                )
                for v in named.values():
                    check(
                        set(v) == set(LETTERS) and all(map(math.isfinite, v.values())), "bad logit"
                    )
                logits[method, seed] = named
        info = {
            "profile": config["profile"],
            "raw_waves": n,
            "confirmation_waves": n_confirm,
            "training": labels(training, config, table),
            "critic": critic(catalog, records("votes")),
            "cell_drift": drift(table, confirm),
            "launch_spread": w_time,
            "confirm_spread": c_time,
        }
        diagnostics = data("diagnostics")
        for key in ("training_cases", "matched_pairs", "changed_labels"):
            check(info["training"][key] == diagnostics[key], "training counts disagree")
        check(
            info["critic"]["all"].get("YY", 0) + info["critic"]["all"].get("XX", 0)
            == diagnostics["critic_order_disagreements"],
            "vote counts disagree",
        )
        for split in ["test", "transfer", "confirmation"]:
            if split == "transfer" and not transfer:
                continue
            second = split == "confirmation"
            named = "test" if second else split
            ev = [r for r in cases if r["kind"] == "neutral" and r["split"] == named]
            reports = csv_table(("confirmation/" if second else "") + "contrasts")
            (reported,) = [r for r in reports if r["primary"] == "True" and r["split"] == split]
            info[split] = summarize(
                ev, config, table, confirm if second else None, logits, reported
            )
        return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    args = parser.parse_args()
    print(
        json.dumps(
            [audit(path) for path in args.archives], indent=2, sort_keys=True, allow_nan=False
        )
    )
