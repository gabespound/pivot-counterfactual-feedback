#!/usr/bin/env python3
"""Independent PIVOT2 primary analysis. Python 3.10+, standard library only.

Run: python3 check_primary.py PIVOT2-study2-results.zip

The ZIP is read as data, never extracted or imported. The check uses the recorded
design, case assignments, request timings and saved action logits. It recomputes
the two-state payoffs, choices, exact within-cell permutations and uncertainty.
It neither trains a model nor authenticates the original measurement process.
"""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import TextIOWrapper
from itertools import permutations, product
import json
import math
import random
from statistics import fmean, median, quantiles
import sys
from zipfile import ZipFile, BadZipFile

BASE = "runs/study2/"
CF, TERM = "counterfactual", "terminal"
SEEDS = [101, 202, 303, 404, 505]
ACTS = ["keep", "ship1", "ship2", "probe1", "probe2", "ask"]
FEES = dict(zip(ACTS, [0, 0, 0, .04, .04, .015]))
PASSES = ["test", "confirmation"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(where, actual, expected):
    if not math.isclose(actual, float(expected), rel_tol=1e-10, abs_tol=1e-11):
        raise ValueError(f"{where}: computed {actual!r}, archived {expected!r}")


def hash_seed(*items):
    # Same canonical encoding and reduction as the recorded randomization.
    encoded = json.dumps(items, separators=(",", ":")).encode("ascii")
    return int.from_bytes(sha256(encoded).digest()[:4], "big") % 2147483647


def inventory(z):
    names = z.namelist()
    require(len(set(names)) == len(names), "Duplicate ZIP names")
    checks = {}
    for line in z.read("SHA256SUMS").decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name not in checks, f"Repeated checksum for {name}")
        checks[name] = digest
    require(set(names) == set(checks) | {"SHA256SUMS"}, "ZIP inventory differs from SHA256SUMS")
    for name, expected in checks.items():
        h = sha256()
        with z.open(name) as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                h.update(part)
        require(h.hexdigest() == expected, f"SHA-256 mismatch for {name}. Obtain an intact ZIP.")
    print(f"Verified {len(checks)} member checksums.")


def json_lines(z, name):
    with z.open(BASE + name) as f:
        for raw in f:
            yield json.loads(raw)


def test_devices(z, manifest):
    """Recover the primary devices from the split, not from a hardware list."""
    measured = [g["id"] for host in manifest["machines"].values() for g in host.get("gpus", [])]
    require(len(measured) == len(set(measured)), "Repeated device identifier")
    primary = set()
    transfer = set()
    for row in json_lines(z, "cases.jsonl"):
        if row["split"] == "test":
            primary.add(row["gpu"])
        elif row["split"] == "transfer":
            transfer.add(row["gpu"])
    require(primary and not primary & transfer, "Invalid evaluation cohorts")
    require(primary | transfer == set(measured), "Cohorts do not match recorded devices")
    return sorted(primary)


def read_timings(z, test, menu, gpus):
    # Reconstruct throughput from generated tokens and the interval from first
    # request start to last completion. Request delays are recorded in ms.
    buckets = defaultdict(dict)
    for phase, filename in enumerate(["waves.jsonl", "confirm.jsonl"]):
        for w in json_lines(z, filename):
            b, kind = w["workload"].split("-")
            gpu, setting, rep = w["gpu"], w["config"], w["rep"]
            if b not in test or gpu not in gpus or setting not in menu:
                continue
            part = "confirmation" if phase else "preview" if kind == "preview" else "probe" if rep < 2 else "test"
            key = b, gpu, setting, part
            require(kind in ("preview", "target") and (not phase or kind == "target"),
                    f"Unexpected workload {w['workload']}")
            req = w["requests"]
            pt, gt, count = test[b][kind]
            require(len(req) == count and all(r["prompt_tokens"] == pt and r["generated_tokens"] == gt
                                             for r in req), f"Unexpected request count or size {key}")
            elapsed_ns = max(round(r["offset_ms"] * 1e6) + round(r["latency_ms"] * 1e6) for r in req)
            rate = (count * gt) / (elapsed_ns / 1e9)
            wait = max(r["ttft_ms"] for r in req)
            compare((key, rep, "rate"), rate, w["throughput"])
            compare((key, rep, "TTFT"), wait, w["ttft_ms"])
            require(rep not in buckets[key], f"Duplicate wave {key} rep {rep}")
            buckets[key][rep] = rate, wait
    expected = {"preview": range(5), "probe": range(2), "test": range(2, 5), "confirmation": range(3)}
    result = {}
    for key in product(test, gpus, menu, expected):
        group = buckets[key]
        require(set(group) == set(expected[key[-1]]), f"Incomplete wave grid {key}")
        pair = tuple(median(column) for column in zip(*group.values()))
        result[key] = tuple(round(v, 2) for v in pair) if key[-1] == "preview" else pair
    print(f"Reconstructed {sum(map(len, buckets.values())):,} menu-B test waves, including remeasurement.")
    return result


def episode(row, design, timings):
    """Reconstruct outcomes before ever using the stored payoff fields."""
    names = row["names"]
    b, gpu, p = row["block"], row["gpu"], row["p"]
    slots = [design[n]["lanes"] for n in names]
    require(sorted(slots) == [1, 2, 4], f"Bad slot set for {row['unit']}")
    require(row["ask_cost"] == .015 and row["probe_cost"] == .04, "Expected default prices")

    def table(part):
        return [timings[b, gpu, name, part] for name in names]

    def legal(t, i, state):
        return t[i][1] <= (1.05 if state == 0 else 2.) * t[0][1] and (state == 1 or slots[i] <= slots[0])

    def score(t, i, prior):
        return t[i][0] * (prior * legal(t, i, 0) + (1 - prior) * legal(t, i, 1))

    pre, probe = table("preview"), table("probe")
    require([list(v) for v in pre] == row["features"]["preview"], f"Preview mismatch {row['unit']}")
    forecast = max(range(3), key=lambda i: score(pre, i, p))
    require(row["heuristic"] == ACTS[forecast], f"Forecast mismatch {row['unit']}")
    tests = [i if score(probe, i, p) > probe[0][0] else 0 for i in (1, 2)]
    # Remeasurement only changes the payoff table, never the deployment.
    picks = [dict(zip(ACTS, [0, 1, 2, *tests, max(range(3), key=lambda i: score(pre, i, 1 - s))]))
             for s in range(2)]
    out = {}
    for part in PASSES:
        t = table(part)
        utilities, violations, withheld = [], [], []
        for s in range(2):
            ok = [legal(t, i, s) for i in range(3)]
            best = max(t[i][0] for i in range(3) if ok[i])
            base = [t[i][0] / best if ok[i] else 0. for i in range(3)]
            rewards = {a: max(0., base[j] - FEES[a]) for a, j in picks[s].items()}
            bad = {a: int(not ok[j]) for a, j in picks[s].items()}
            if part == "test":
                for a, j in picks[s].items():
                    old = row["worlds"][s][a]
                    require(names[j] == old["picked"] and bad[a] == old["violation"],
                            f"Deployment or violation mismatch {row['unit']}/{s}/{a}")
                    compare((row["unit"], s, a), rewards[a], old["reward"])
            utilities.append(rewards)
            violations.append(bad)
            withheld.append(max(0., base[forecast] - FEES["ask"]))
        expected = {a: p * utilities[0][a] + (1 - p) * utilities[1][a] for a in ACTS}
        if part == "test":
            for a in ACTS:
                compare((row["unit"], a), expected[a], row["expected"][a])
        out[part] = (expected, utilities, violations, p * withheld[0] + (1 - p) * withheld[1])
    return out


def panel(z, design, timings, blocks, gpus):
    groups = defaultdict(dict)
    eval_ids = set()
    for r in json_lines(z, "cases.jsonl"):
        if r["split"] == "train":
            continue
        require(r["case_id"] not in eval_ids, f"Duplicate case {r['case_id']}")
        eval_ids.add(r["case_id"])
        if (r["split"], r["menu"], r["regime"]) != ("test", "unseen", "capacity"):
            continue
        if r["price"] in ("center", "remap"):
            groups[r["group"]][r["price"]] = r
    expected = json.loads(z.read(BASE + "design.json"))["eval_prompts"]
    require(len(eval_ids) == expected and len(groups) == len(blocks) * len(gpus) * 4,
            "Unexpected evaluation dimensions")
    cells = defaultdict(list)
    for pair in groups.values():
        r, t = pair["center"], pair["remap"]
        action_list = [r["mapping"][k] for k in "ABCDEF"]
        require(set(action_list) == set(ACTS) and [t["mapping"][k] for k in "ABCDEF"] ==
                action_list[3:] + action_list[:3], f"Invalid letter permutation {r['unit']}")
        cells[r["block"], r["gpu"]].append((r, t, episode(r, design, timings)))
    require(set(cells) == set(product(blocks, gpus)), "Incomplete test panel")
    for k, items in cells.items():
        require(sorted(r["p"] for r, _, _ in items) == [.2, .4, .6, .8], f"Unbalanced priors {k}")
    return cells, eval_ids


def choose(r, logits):
    require(len(logits) == 6 and all(math.isfinite(v) for v in logits), f"Invalid logits {r['case_id']}")
    tied = [r["mapping"][letter] for letter, v in zip("ABCDEF", logits) if v == max(logits)]
    return min(tied, key=lambda a: hash_seed("tie", r["unit"], a)), tied


def evaluate(z, cells, eval_ids):
    rows = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    for method, seed in product((CF, TERM), SEEDS):
        folder = BASE + f"fits/1.5B/{method}/{seed}/"
        scores = json.loads(z.read(folder + "predictions.json"))
        require(set(scores) == eval_ids, f"{folder} missing or unexpected logit keys")
        for (block, gpu), items in cells.items():
            chosen = [choose(r, scores[r["case_id"]]) for r, _, _ in items]
            flipped = [choose(t, scores[t["case_id"]])[0] for _, t, _ in items]
            actions = [a for a, _ in chosen]
            counts[method, seed].update(actions)
            for part in PASSES:
                slot = rows[part, method, seed, block]
                # Explicitly enumerate all 4! reassignments, including duplicate
                # arrangements induced by repeated semantic choices.
                payoffs = [both[part][0] for _, _, both in items]
                shuffled = fmean(1 - payoff[a] for perm in permutations(actions)
                                 for payoff, a in zip(payoffs, perm))
                mean_regret = fmean(1 - payoff[a] for payoff, a in zip(payoffs, actions))
                slot["shuffled_regret"].append(shuffled)
                slot["assignment_gain"].append(shuffled - mean_regret)
                for (r, _, both), (a, ties), other in zip(items, chosen, flipped):
                    ev, payoff, violations, withheld = both[part]
                    p = r["p"]
                    fields = dict(expected_regret=1 - ev[a], regret=1 - payoff[r["state"]][a],
                                  ask=a == "ask", keep=a == "keep", probe=a.startswith("probe"),
                                  ship=a.startswith("ship"), remap_flip=a != other, tie=len(ties) > 1,
                                  expected_regret_avg_ties=1 - fmean(ev[t] for t in ties),
                                  violation=p * violations[0][a] + (1 - p) * violations[1][a],
                                  sampled_violation=violations[r["state"]][a], fee=FEES[a],
                                  ask_answer_gain=ev[a] - withheld if a == "ask" else 0.)
                    for metric, v in fields.items():
                        slot[metric].append(v)
    return {k: {m: fmean(v) for m, v in values.items()} for k, values in rows.items()}, counts


def intervals(matrix, draws, crossed):
    # Reuse the archived seed rule and linear percentile convention. Each
    # sampled block column is common to all selected seed rows and both arms.
    n = len(matrix[0])
    block = [fmean(col) for col in zip(*matrix)]
    by_seed = [fmean(row) for row in matrix]
    delete = [fmean(block[:i] + block[i+1:]) for i in range(n)]
    rg = random.Random(hash_seed(82524, "blocks", n))
    rs = random.Random(hash_seed(82524, "paired-training-draws", len(matrix)))
    dist, grid = [], []
    for _ in range(draws):
        columns = rg.choices(range(n), k=n)
        dist.append(fmean(block[j] for j in columns))
        if crossed:
            selected = rs.choices(matrix, k=len(matrix))
            grid.append(fmean(row[j] for row in selected for j in columns))
    bounds = quantiles(dist, n=40, method="inclusive")
    d = dict(estimate=fmean(block), lo=bounds[0], hi=bounds[-1], blocks=n, n_seeds=len(matrix),
             seed_min=min(by_seed), seed_max=max(by_seed), negative_seeds=sum(x < 0 for x in by_seed),
             negative_blocks=sum(x < 0 for x in block), loo_min=min(delete), loo_max=max(delete), draws=draws)
    if crossed:
        bounds = quantiles(grid, n=40, method="inclusive")
        d.update(crossed_lo=bounds[0], crossed_hi=bounds[-1])
    return d, by_seed


def report(z, rows, counts, blocks):
    # CSVs are used only as expected results after reconstructing all cells.
    def table(name):
        with z.open(BASE + name + ".csv") as raw, TextIOWrapper(raw, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if (r["menu"], r["regime"], r["size"]) == ("unseen", "capacity", "1.5B"):
                    yield r

    def index(name, keys, allowed):
        out = {}
        for r in table(name):
            k = tuple(r[s] for s in keys)
            if allowed(r):
                require(k not in out, f"Duplicate {name} row {k}")
                out[k] = r
        return out

    def selected(r):
        return r["split"] in PASSES and r["method"] in (CF, TERM)

    pair = ["split", "method"]
    published = index("by_block_seed", pair + ["seed", "block"], selected)
    expected = len(PASSES) * 2 * len(SEEDS) * len(blocks)
    require(len(published) == len(rows) == expected, "Incomplete block rows across passes")
    for (part, method, seed, b), fields in rows.items():
        r = published[part, method, str(seed), b]
        for field, value in fields.items():
            compare(("by_block_seed", part, method, seed, b, field), value, r[field])
    actions = index("actions", pair + ["seed"], selected)
    summary = index("summary", pair, selected)
    comparisons = index("contrasts", ["split", "metric"],
                        lambda r: r["split"] in PASSES and r["id"] == "counterfactual-terminal")
    for part in PASSES:
        print(f"\n{part.upper()}  1.5B, capacity, menu B, default fees")
        arms = {}
        for method in (CF, TERM):
            for seed in SEEDS:
                for a in ACTS:
                    compare(("actions", method, seed, a), counts[method, seed][a], actions[part, method, str(seed)][a])
            summ = summary[part, method]
            grid = [rows[part, method, seed, b] for seed in SEEDS for b in blocks]
            arm = {k: fmean(r[k] for r in grid) for k in grid[0]}
            for k, v in arm.items():
                compare(("summary", part, method, k), v, summ[k])
            arms[method] = arm
            print(f"  {method:14s} regret {arm['expected_regret']:.9f}   shuffled {arm['shuffled_regret']:.9f}"
                  f"   assignment gain {arm['assignment_gain']:+.9f}")
            totals = sum((counts[method, seed] for seed in SEEDS), Counter())
            print("    " + "  ".join(f"{a} {totals[a]}" for a in ACTS))
        for metric in ("expected_regret", "assignment_gain", "ask_answer_gain",
                       "regret", "violation", "expected_regret_avg_ties"):
            matrix = [[rows[part, CF, seed, b][metric] - rows[part, TERM, seed, b][metric]
                       for b in blocks] for seed in SEEDS]
            primary = part == "test" and metric == "expected_regret"
            boot, seeds = intervals(matrix, 5000 if primary else 1000, part == "test")
            published_row = comparisons[part, metric]
            require(published_row["primary"] == str(primary), f"Primary flag differs for {metric} {part}")
            for k, v in boot.items():
                compare(("contrasts", part, metric, k), v, published_row[k])
            print(f"  CF - terminal {metric:25s} {boot['estimate']:+.9f}  [{boot['lo']:+.9f}, {boot['hi']:+.9f}]")
            if primary:
                print(f"    crossed range [{boot['crossed_lo']:+.9f}, {boot['crossed_hi']:+.9f}]")
                print("    " + "  ".join(f"{k} {v:+.9f}" for k, v in zip(SEEDS, seeds)))
                print(f"    {boot['negative_blocks']}/{len(blocks)} negative blocks"
                      f"   leave-one-out [{boot['loo_min']:+.9f}, {boot['loo_max']:+.9f}]")
        uniform = arms[CF]["shuffled_regret"] - arms[TERM]["shuffled_regret"]
        gap = arms[CF]["expected_regret"] - arms[TERM]["expected_regret"]
        gain = arms[CF]["assignment_gain"] - arms[TERM]["assignment_gain"]
        compare((part, "decomposition"), gap, uniform - gain)
        print(f"  Regret difference {gap:+.9f} = shuffled difference {uniform:+.9f} - assignment difference ({gain:+.9f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Path to the study2 evidence ZIP")
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        inventory(z)
        cfg = json.loads(z.read(BASE + "config.json"))
        manifest = json.loads(z.read(BASE + "manifest.json"))
        require(manifest["simulated"] is False, "Not a real study")
        require(cfg["seed"] == 82524 and cfg["seeds"] == SEEDS and cfg["bootstrap"] == 5000,
                "Wrong design seeds or bootstrap count")
        test = {b["name"]: b for b in cfg["blocks"] if b["split"] == "test"}
        menu = {q["name"]: q for q in cfg["configs"][6:]}
        require(len(test) == 36 and len(menu) == 6, "Expected 36 test workloads and six menu-B settings")
        gpus = test_devices(z, manifest)
        timings = read_timings(z, test, menu, gpus)
        cells, ids = panel(z, menu, timings, test, gpus)
        rows, counts = evaluate(z, cells, ids)
        report(z, rows, counts, sorted(test))
    print("\nPASS. Both passes, ten fitted policies, all matched block rows and twelve contrasts agree.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, IndexError, TypeError, BadZipFile, ZeroDivisionError) as error:
        sys.exit(f"CHECK FAILED. Check the archive version and the indicated member or value. {error}")
