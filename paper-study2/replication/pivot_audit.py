#!/usr/bin/env python3
"""Independent PIVOT2 checks, Python 3.10+ with no dependencies.

Run python3 pivot_audit.py PATH, where PATH is the PIVOT2 evidence ZIP
or the root of its extracted tree. Print a JSON report to stdout.
This script never executes code from the archive. Its post-hoc analyses
are descriptive checks on retained predictions, not additional trials.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import fmean
from zipfile import ZipFile


def ensure(ok, label):
    if not ok:
        raise ValueError(label)


def key(*args):
    val = json.dumps(args, separators=(",", ":"), ensure_ascii=False).encode()
    return int(sha256(val).hexdigest()[:8], 16) % 2147483647


def bounds(draws):
    ordered = sorted(draws)

    def percentile(q):
        h = q * (len(draws) - 1)
        i = int(h)
        return ordered[i] + (h - i) * (ordered[math.ceil(h)] - ordered[i])

    return [percentile(.025), percentile(.975)]


def primary_scope(r):
    return r["split"] == "test" and r["menu"] == "unseen" and r["regime"] == "capacity"


def credited(x, y):
    return 1.0 if x > y else .5 if x == y else 0.


def deploy(action):
    return action in {"ship1", "ship2"}


def conflicts(r):
    for a, b in combinations(r["expected"], 2):
        strict, loose = [w[a]["reward"] - w[b]["reward"] for w in r["worlds"]]
        eu = r["expected"][a] - r["expected"][b]
        prob = r["p"] * (strict > 0) + (1 - r["p"]) * (loose > 0)
        if min(abs(strict), abs(loose), abs(eu), abs(prob - .5)) > 1e-9:
            if (prob > .5) != (eu > 0):
                yield (a, b) if eu > 0 else (b, a)


def chosen(r, pred):
    scores = {r["mapping"][a]: s for a, s in zip("ABCDEF", pred[r["case_id"]], strict=True)}
    best = max(scores.values())
    tied = [a for a, s in scores.items() if s == best]
    return min(tied, key=lambda a: key("tie", r["unit"], a)), scores


def audit(read):
    def load(name):
        return json.loads(read(name))

    def from_csv(name):
        return list(csv.DictReader(read(name).decode().splitlines()))

    config = load("config.json")
    seeds = config["seeds"]
    blocks = sorted(b["name"] for b in config["blocks"] if b["split"] == "test")
    cases, remaps = {}, {}
    for r in map(json.loads, read("cases.jsonl").splitlines()):
        if primary_scope(r):
            if r["price"] == "center":
                cases[r["unit"]] = r
            if r["price"] == "remap":
                remaps[r["unit"]] = r
    test_devices = {r["gpu"] for r in cases.values()}
    block_count = len(test_devices) * len(config["priors"])
    ensure(block_count and len(cases) == len(blocks) * block_count
           and cases.keys() == remaps.keys(), "unbalanced case grid")
    for u, r in cases.items():
        ensure(r["expected"] == remaps[u]["expected"], "altered remap outcomes")
        for a, eu in r["expected"].items():
            lo, hi = [w[a]["reward"] for w in r["worlds"]]
            ensure(abs(eu - (r["p"] * lo + (1 - r["p"]) * hi)) < 1e-12, "expected payoff mismatch")

    # Post hoc. Collapse alternatives to two classes and score all pairs
    # without using prompts, outcomes or fitted parameters to select actions.
    pairs = {u: list(conflicts(r)) for u, r in cases.items()}
    class_counts = Counter()
    for ps in pairs.values():
        for better, worse in ps:
            if deploy(better) == deploy(worse):
                class_counts["tie"] += 1
            elif deploy(worse):
                class_counts["correct"] += 1
            else:
                class_counts["incorrect"] += 1
    n = sum(class_counts.values())
    static = (class_counts["correct"] + .5 * class_counts["tie"]) / n
    report = {"post_hoc_conflict_control": dict(class_counts, n_pairs=n,
              n_cases_with_pairs=sum(bool(v) for v in pairs.values()), score=static)}
    # Secondary post-hoc diagnostic. Restrict to choices between Keep, Ask,
    # Test 1 and Test 2. Keep the original half credit for equal logits.
    restricted = {u: [(a, b) for a, b in ps if not deploy(a) and not deploy(b)]
                  for u, ps in pairs.items()}
    usable = [u for u, ps in restricted.items() if ps]
    no_deploy = dict(n_pairs=sum(map(len, restricted.values())), n_cases=len(usable),
                     n_blocks=len({cases[u]["block"] for u in usable}), agreement={})
    report["post_hoc_neither_is_deploy"] = no_deploy
    mat = {}
    rankings = {(r["method"], int(r["seed"])): r for r in from_csv("conflict_pairs.csv")
                if primary_scope(r) and r["size"] == "1.5B"}
    by_method = {}
    rows = [r for r in from_csv("summary.csv") if primary_scope(r) and r["size"] == "1.5B"]
    for method in ["counterfactual", "terminal", "composition", "win"]:
        acc, risk, shuffled, remap, changed, shipped = [], [], [], [], [], 0
        restricted_scores = []
        by_class = Counter()
        for seed in seeds:
            pred = load(f"fits/1.5B/{method}/{seed}/predictions.json")
            scores = []
            cells = defaultdict(list)
            per_block = defaultdict(list)
            for u, r in cases.items():
                action, logits = chosen(r, pred)
                other, _ = chosen(remaps[u], pred)
                scores.extend(credited(logits[a], logits[b]) for a, b in pairs[u])
                restricted_scores.extend(credited(logits[a], logits[b]) for a, b in restricted[u])
                val = r["expected"][action]
                shipped += int(deploy(action))
                cls = "deploy" if deploy(action) else "test" if action.startswith("probe") else action
                # Post hoc. Decompose regret minus Keep exactly by mutually
                # exclusive first-action classes, including follow-up outcomes.
                by_class[cls] += r["expected"]["keep"] - val
                changed.append(int(other != action))
                remap.append(1 - r["expected"][other])
                risk.append(1 - val)
                per_block[r["block"]].append(1 - val)
                cells[r["block"], r["gpu"]].append((action, r["expected"]))
            for cell in cells.values():
                ensure(len(cell) == 4, "wrong number of cases per cell")
                shuffled.append(fmean(1 - rewards[a] for a, _ in cell for _, rewards in cell))
            for block in blocks:
                ensure(len(per_block[block]) == block_count, "wrong number of cases per block")
                mat[method, seed, block] = fmean(per_block[block])
            acc.append(fmean(scores))
            ranking = rankings[method, seed]
            ensure(len(scores) == n == int(ranking["conflicting_pairs"]), "conflict counts")
            ensure(abs(acc[-1] - float(ranking["fraction_agree_utility"])) < 1e-10, "conflict score")
        ensure(len(restricted_scores) == len(seeds) * no_deploy["n_pairs"], "restricted counts")
        no_deploy["agreement"][method] = fmean(restricted_scores)
        observed = dict(expected_regret=fmean(risk), shuffled_regret=fmean(shuffled),
                        remap_flip=fmean(changed))
        summary = next(r for r in rows if r["method"] == method)
        ensure(all(abs(x - float(summary[k])) < 1e-10 for k, x in observed.items()), "summary mismatch")
        by_method[method] = dict(observed, n_predictions=len(risk), direct_deploy=shipped,
                                conflict_agreement=fmean(acc), post_hoc_remap_regret=fmean(remap),
                                post_hoc_regret_above_keep={k: v / len(risk) for k, v in by_class.items()})
    report["primary_scope"] = by_method
    diffs = [[mat["counterfactual", s, b] - mat["terminal", s, b] for b in blocks] for s in seeds]
    block_effects = [fmean(col) for col in zip(*diffs)]
    rng_block = random.Random(key(config["seed"], "blocks", len(blocks)))
    rng_seed = random.Random(key(config["seed"], "paired-training-draws", len(seeds)))
    sampled_blocks, sampled_crossed = [], []
    for _ in range(config["bootstrap"]):
        selected = rng_block.choices(range(len(blocks)), k=len(blocks))
        runs = rng_seed.choices(diffs, k=len(seeds))
        sampled_blocks.append(fmean(block_effects[j] for j in selected))
        sampled_crossed.append(fmean(row[j] for row in runs for j in selected))
    primary = dict(estimate=fmean(block_effects))
    primary["lo"], primary["hi"] = bounds(sampled_blocks)
    primary["crossed_lo"], primary["crossed_hi"] = bounds(sampled_crossed)
    row, = [r for r in from_csv("contrasts.csv") if r["primary"] == "True"]
    ensure(all(abs(v - float(row[k])) < 1e-10 for k, v in primary.items()), "bootstrap mismatch")
    primary["negative_blocks"] = sum(v < 0 for v in block_effects)
    primary["by_seed"] = dict(zip(seeds, map(fmean, diffs)))
    primary["post_hoc_exclude_505"] = fmean(x for s, x in primary["by_seed"].items() if s != 505)
    report["primary"] = primary

    # Number training device classes in schedule order, independent of hosts and models.
    classes, devices, variants = {}, Counter(), Counter()
    for size, arm, s in load("design.json")["schedule"]:
        m = load(f"fits/{size}/{arm}/{s}/metrics.json")
        device_class = classes.setdefault(m["device"], f"class {len(classes) + 1}")
        devices[device_class] += 1
        if "pivot_boost" in m:
            x = m["pivot_boost"]
            variants[f"batch {x['effective_eval_batch']}"] += 1
            variants["retried_after_drift"] += any(t.get("retry") == "batch_drift" for t in x["attempts"])
    report["fit_devices"] = dict(devices)
    report["alternate_evaluation"] = dict(variants)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    p = parser.parse_args().evidence
    with (nullcontext(p) if p.is_dir() else ZipFile(p)) as root:
        def read(name):
            path = "runs/study2/" + name
            return (root / path).read_bytes() if isinstance(root, Path) else root.read(path)
        print(json.dumps(audit(read), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
