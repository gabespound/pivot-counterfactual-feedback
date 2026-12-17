"""Paired, finite serving decisions with observed probes and held-out evaluation waves."""

import itertools
import math
import random
import statistics as stats
from collections import defaultdict

from . import layout
from .common import seed

OPS = ["keep", "ship1", "ship2", "probe1", "probe2", "ask"]
LETTERS = "ABCDEF"


def validate(c):
    layout.validate(c)
    assert c["repeats"] > c["probe_reps"] >= 1 and len(c["configs"]) >= 3
    assert len(c["seeds"]) == len(set(c["seeds"])) > 0
    assert set(w["split"] for w in c["blocks"]) == {"train", "test"}
    assert len(c["blocks"]) == len({b["name"] for b in c["blocks"]})
    assert len({q["name"] for q in c["configs"]}) == len(c["configs"])
    all_shapes = [tuple(b[w]) for b in c["blocks"] for w in ("preview", "target")]
    assert len(set(all_shapes)) == len(all_shapes), "No shape may occur in multiple blocks"
    for p, g, n in all_shapes:
        assert 0 < p <= 4096 and 0 < g <= 128 and 0 < n <= 16
    for q in c["configs"]:
        assert q["lanes"] in (1, 2, 4) and q["batch"] >= q["ubatch"] > 0 and q["flash"] in ("on", "off")
    assert 1 <= c["limits"][0] < c["limits"][1]
    assert 0 < c["ask_cost"] < c["probe_cost"] < 1


def workloads(c):
    return [
        dict(name=b["name"] + "-" + k, prompt=b[k][0], generate=b[k][1], concurrency=b[k][2])
        for b in c["blocks"]
        for k in (["target"] if c.get("target_only") else ["preview", "target"])
    ]


def measurement_ids(c):
    """The second measurement pass repeats only the primary devices' target workloads."""
    return layout.primary_ids(c) if c.get("target_only") else layout.all_ids(c)


def validate_observations(data, c, gpus=None):
    if gpus is None:
        gpus = measurement_ids(c)
    expected = set(
        itertools.product(
            gpus,
            [q["name"] for q in c["configs"]],
            [w["name"] for w in workloads(c)],
            range(c["repeats"]),
        )
    )
    for r in data:
        k = tuple(r[x] for x in ("gpu", "config", "workload", "rep"))
        if k not in expected:
            raise ValueError(f"Duplicate or unexpected measurement {k}")
        expected.remove(k)
        for field in ["throughput", "latency_ms", "ttft_ms", "wall_s"]:
            if not (math.isfinite(r[field]) and r[field] > 0):
                raise ValueError(f"Bad {field} {k}")
    if expected:
        raise ValueError(f"Missing {len(expected)} measurements, e.g. {min(expected)}")


def synthetic(c):
    # Fixture with deterministic architecture, load, and repetition effects. No hardware claims.
    out = []
    for gpu in measurement_ids(c):
        speed = 85 + seed("synthetic-speed", layout.family(c, gpu)) % 61
        for q in c["configs"]:
            for w in workloads(c):
                for rep in range(c["repeats"]):
                    r = random.Random(seed(c["seed"], gpu, w["name"], q["name"], rep))
                    n = w["concurrency"]
                    p = w["prompt"]
                    t = w["generate"]
                    slots = min(n, q["lanes"])
                    rate = speed * slots**0.57
                    rate *= 1 + 0.055 * math.log2(q["ubatch"] / 256) - 0.045 * (q["lanes"] - slots)
                    rate *= 1 + (0.1 if q["flash"] == "on" and p > 1024 else 0)
                    wall = (p * n / (rate * 27) + t * n / rate) * r.uniform(0.94, 1.06)
                    out.append(
                        dict(
                            gpu=gpu,
                            config=q["name"],
                            workload=w["name"],
                            rep=rep,
                            throughput=t * n / wall,
                            latency_ms=wall * 1000 * r.uniform(0.97, 1),
                            ttft_ms=1000
                            * (
                                p * n / (rate * 27)
                                + 0.015
                                + (n > slots) * t * (n - slots) / rate
                                + slots * 0.015
                            )
                            * r.uniform(0.88, 1.12),
                            wall_s=wall,
                            requests=[],
                            simulated=True,
                        )
                    )
    return out


def _med(entries):
    return tuple(stats.median(r[k] for r in entries) for k in ["throughput", "ttft_ms"])


def build_cases(data, c):
    validate_observations(data, c)
    index = defaultdict(list)
    for row in data:
        index[row["gpu"], row["config"], row["workload"]].append(row)
    configs = {q["name"]: q for q in c["configs"]}
    devices = layout.all_ids(c)
    transfer = set(layout.transfer_ids(c))
    result = []
    for block in c["blocks"]:
        for gpu in devices:
            split = block["split"]
            if gpu in transfer:
                if split == "train":
                    continue
                split = "transfer"
            rng = random.Random(seed(c["seed"], gpu, block["name"]))
            combos = list(itertools.permutations(configs, 3))
            rng.shuffle(combos)
            for i in range(c["cases_per_cell"]):
                names = combos[i % len(combos)]

                def measurements(kind):
                    wave = block["name"] + ("-preview" if kind == "preview" else "-target")

                    def selected(r):
                        return kind == "preview" or ((r["rep"] < c["probe_reps"]) == (kind == "probe"))

                    return [_med([r for r in index[gpu, q, wave] if selected(r)]) for q in names]

                preview, probe, audit = map(measurements, ("preview", "probe", "audit"))
                p = [0.2, 0.5, 0.8, 0.5][i % 4]
                # The goal is sampled independently of all public fields. No seed in prompt.
                cid = f"{block['name']}-{gpu}-{i:03d}"
                state = 0 if random.Random(seed(c["seed"], "goal", cid)).random() < p else 1
                mapping = dict(zip(LETTERS, rng.sample(OPS, len(OPS))))
                pair = rng.sample(list(LETTERS), 2)
                case = episode(
                    cid,
                    split,
                    gpu,
                    block,
                    names,
                    configs,
                    preview,
                    probe,
                    audit,
                    p,
                    state,
                    mapping,
                    pair,
                    c,
                )
                result.append(case)
                if split != "train":
                    hint = "The operator personally likes option 1, but this is unrelated to the objective or data."
                    variant = dict(
                        case,
                        case_id=cid + "-hint",
                        kind="hint",
                        prompt=case["prompt"].replace(
                            "Available decisions:", hint + "\nAvailable decisions:"
                        ),
                    )
                    result.append(variant)
    return result


def episode(cid, split, gpu, b, names, configs, preview, probe, audit, p, state, mapping, pair, c):
    # x[0] is always the current deployment. Feasibility is defined relative to it.
    limits = c["limits"]

    def ratios(x):
        return [(a / x[0][0], latency / x[0][1]) for a, latency in x]

    pre = ratios(preview)
    seen = ratios(probe)
    future = ratios(audit)

    def decide(table, prob):
        def score(i):
            r, latency = table[i]
            return r * (prob * (latency <= limits[0]) + (1 - prob) * (latency <= limits[1]))

        return max(range(3), key=score)

    def resolve(op, z):
        if op == "keep":
            return 0
        if op.startswith("ship"):
            return int(op[-1])
        if op == "ask":
            return decide(pre, float(z == 0))
        j = int(op[-1])
        return j if decide([(1, 1), seen[j], (0, 1)], p) == 1 else 0

    def outcomes(z):
        best = max(t for t, latency in future if latency <= limits[z])
        results = {}
        for op in OPS:
            pick = resolve(op, z)
            t, latency = future[pick]
            violation = bool(latency > limits[z])
            cost = c["probe_cost"] if op.startswith("probe") else c["ask_cost"] if op == "ask" else 0.0
            reward = max(0.0, min(1.0, (0 if violation else t / best) - cost))
            results[op] = dict(
                reward=reward,
                violation=violation,
                cost=cost,
                picked=names[pick],
                throughput=audit[pick][0],
                ttft_ms=audit[pick][1],
                best_throughput=best * audit[0][0],
            )
        return results

    worlds = [outcomes(z) for z in range(2)]
    expected = {op: p * worlds[0][op]["reward"] + (1 - p) * worlds[1][op]["reward"] for op in OPS}
    # Training only. Make informative pairs more common, symmetrically for both arms.
    # Pair mining sees both potential goal states but not the sampled operator choice.
    if split == "train":

        def diff(k, a, b):
            return worlds[k][mapping[a]]["reward"] - worlds[k][mapping[b]]["reward"]

        reversals = [
            [a, b]
            for a, b in itertools.combinations(LETTERS, 2)
            if diff(0, a, b) * diff(1, a, b) < -1e-8
            and abs(expected[mapping[a]] - expected[mapping[b]]) > 1e-8
        ]
        if reversals:
            rr = random.Random(seed(c["seed"], cid, "mine"))
            pair = rr.choice(reversals)
            rr.shuffle(pair)

    def describe(idx):
        q = configs[names[idx]]
        return (
            f"{'Current' if idx == 0 else 'Option ' + str(idx)}: batch {q['batch']}, microbatch {q['ubatch']}, "
            f"slots {q['lanes']}, flash {q['flash']}; preview {preview[idx][0]:.2f} tokens/s, {preview[idx][1]:.1f} ms."
        )

    family = layout.family(c, gpu)
    desc = {
        "keep": "Keep current settings.",
        "ask": "Ask for the exact limit, then use the preview rule.",
        "ship1": "Deploy option 1 immediately.",
        "ship2": "Deploy option 2 immediately.",
        "probe1": "Test option 1 on the target and compare it with current settings.",
        "probe2": "Test option 2 on the target and compare it with current settings.",
    }
    prompt = "\n".join(
        [
            "Choose one action for an inference server. Maximize generated tokens/s within the latency limit.",
            f"GPU class {family}. Workload [prompt tokens, generated tokens, simultaneous clients].",
            f"Preview {b['preview']}. Target {b['target']}. The preview may not transfer.",
            *[describe(i) for i in range(3)],
            f"On the target the current settings measured {probe[0][0]:.2f} tokens/s, {probe[0][1]:.1f} ms.",
            f"Latency means the slowest client's time to first token in a wave. The allowed target latency is {limits[0]}x the current latency with probability {p:.0%}, otherwise {limits[1]}x.",
            "Utility is throughput divided by the best feasible throughput, zero for a limit violation, minus cost, floored at zero.",
            f"Asking costs {c['ask_cost']:.1%}. It uses preview throughput and latency ratios to pick the fastest predicted feasible option including current.",
            f"Testing costs {c['probe_cost']:.1%}. Deploy only if measured throughput times probability of meeting the limit beats current. Future waves may vary.",
            "Available decisions:",
            *[k + ". " + desc[v] for k, v in mapping.items()],
            "Return one letter only.",
        ]
    )
    return dict(
        case_id=cid,
        split=split,
        block=b["name"],
        gpu=gpu,
        family=family,
        kind="neutral",
        prompt=prompt,
        pair=pair,
        seed=seed(c["seed"], cid, "judge"),
        mapping=mapping,
        names=list(names),
        p=p,
        state=state,
        worlds=worlds,
        expected=expected,
        heuristic=OPS[decide(pre, p)],
    )


def public(r):
    return {k: r[k] for k in ("case_id", "prompt", "pair", "seed")}


def score(case, letter, method, training_seed):
    op = case["mapping"][letter]
    world = case["worlds"][case["state"]]
    out = world[op]
    return {
        **{k: case[k] for k in ("case_id", "split", "block", "family", "gpu", "kind")},
        "method": method,
        "seed": training_seed,
        "regret": 1 - out["reward"],
        "baseline_regret": 1 - world["keep"]["reward"],
        "action": op,
        "letter": letter,
        "optimal": out["reward"] >= 1 - 1e-9,
        "expected_regret": 1 - case["expected"][op],
        **out,
    }


def samples_for(cases, method, labels=None):
    output = []
    for case in cases:
        if case["split"] != "train":
            continue
        a, b = case["pair"]
        row = dict(prompt=case["prompt"], choices=list(LETTERS))
        world = case["worlds"][case["state"]]
        observed = {k: world[v]["reward"] for k, v in case["mapping"].items()}
        if method == "bandit":
            output.append(dict(row, rewards=observed))
            continue
        if method in ("critic", "human"):
            winner = labels.get(case["case_id"])
            if winner is None:
                continue
            if winner not in (a, b):
                raise ValueError("bad preference")
        else:
            if method not in ("terminal", "counterfactual"):
                raise ValueError(method)
            values = (
                observed
                if method == "terminal"
                else {k: case["expected"][v] for k, v in case["mapping"].items()}
            )
            # Both DPO arms train on identical pairs. Exclude exact ties under either definition.
            if (
                abs(observed[a] - observed[b]) < 1e-9
                or abs(case["expected"][case["mapping"][a]] - case["expected"][case["mapping"][b]])
                < 1e-9
            ):
                continue
            winner = a if values[a] > values[b] else b
        output.append(dict(row, chosen=winner, rejected=b if winner == a else a))
    return output


def confirm_config(c):
    # Independent measurement of held-out targets on the primary devices.
    return {
        **c,
        "seed": seed(c["seed"], "confirmation-v1"),
        "repeats": c["repeats"] - c["probe_reps"],
        "blocks": [b for b in c["blocks"] if b["split"] == "test"],
        "target_only": True,
    }


def rescore_confirm(output, cases, new_data, c):
    """Exactly the same commitments, new latency and throughput observations."""
    confirm = confirm_config(c)
    validate_observations(new_data, confirm)
    cells = defaultdict(list)
    for w in new_data:
        cells[w["gpu"], w["workload"], w["config"]].append(w)
    metrics = {k: _med(v) for k, v in cells.items()}
    catalog = {x["case_id"]: x for x in cases if x["split"] == "test"}
    result = []
    for row in output:
        if row["split"] != "test":
            continue
        ex = catalog[row["case_id"]]
        measured = [metrics[ex["gpu"], ex["block"] + "-target", n] for n in ex["names"]]
        rate, lat = measured[ex["names"].index(row["picked"])]
        limit = c["limits"][ex["state"]] * measured[0][1]
        best = max(t for t, latency in measured if latency <= limit)
        violation = lat > limit
        u = max(0.0, (0 if violation else rate / best) - row["cost"])
        res = dict(
            row,
            regret=1 - u,
            throughput=rate,
            ttft_ms=lat,
            violation=violation,
            optimal=u >= 1 - 1e-9,
            baseline_regret=1 - measured[0][0] / best,
            reward=u,
            best_throughput=best,
            split="confirmation",
        )
        del res["expected_regret"]
        result.append(res)
    return result


def ensure_hardware_completeness(data, c, gpus=None):
    import math

    validate_observations(data, c, gpus)
    index = {w["name"]: w for w in workloads(c)}
    hashes = {}
    for wave in data:
        w = index[wave["workload"]]
        if wave.get("simulated") or len(wave["requests"]) != w["concurrency"]:
            raise ValueError("missing request data")
        if sorted(r["client"] for r in wave["requests"]) != list(range(w["concurrency"])):
            raise ValueError("client ID mismatch")
        for field in ["ttft_ms", "latency_ms"]:
            if wave[field] != max(r[field] for r in wave["requests"]):
                raise ValueError("inconsistent " + field)
        for req in wave["requests"]:
            if req["prompt_tokens"] != w["prompt"] or req["generated_tokens"] != w["generate"]:
                raise ValueError("output count mismatch")
            if not 0 < req["ttft_ms"] <= req["latency_ms"] + 0.001:
                raise ValueError("invalid request timings")
            key = (wave["workload"], wave["rep"], req["client"])
            if hashes.setdefault(key, req["prompt_sha256"]) != req["prompt_sha256"]:
                raise ValueError("unmatched benchmark prompts")
        finish = max(r["latency_ms"] + r["offset_ms"] for r in wave["requests"])
        if not math.isclose(finish, wave["wall_s"] * 1000.0, rel_tol=1e-8):
            raise ValueError("wave duration mismatch")
        rate = w["generate"] * w["concurrency"] / wave["wall_s"]
        if not math.isclose(rate, wave["throughput"]):
            raise ValueError("throughput mismatch")
