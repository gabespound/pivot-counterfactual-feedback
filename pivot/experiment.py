"""Train separate arms in fresh interpreter processes. Replay the experiment without GPU dependencies."""

import math
import random
import subprocess
import sys
from pathlib import Path

from .common import (
    ROOT,
    canon,
    digest,
    filehash,
    freeze,
    lock,
    log,
    read,
    rows,
    save,
    seed,
    write_rows,
)
from .design import LETTERS, OPS, rescore_confirm, samples_for, score
from .report import write_report

PRIMARY = ["counterfactual", "terminal"]


def decisions(cases):
    train = [x for x in cases if x["split"] == "train"]
    ev = [x for x in cases if x["split"] != "train"]
    if not train or not ev:
        raise ValueError("incomplete split")
    if {x["block"] for x in train} & {x["block"] for x in ev}:
        raise ValueError("workload leakage")
    return train, ev


def training_log(cases):
    tr, _ = decisions(cases)
    a, b = [samples_for(tr, k) for k in PRIMARY]
    assert [r["prompt"] for r in a] == [r["prompt"] for r in b]
    return dict(
        training_cases=len(tr),
        matched_pairs=len(a),
        shared_exclusions=len(tr) - len(a),
        changed_labels=sum(x != y for x, y in zip(a, b)),
        changed_fraction=sum(x != y for x, y in zip(a, b)) / max(len(a), 1),
    )


def _choice(row, op):
    return next(k for k, v in row["mapping"].items() if op == v)


def _fixture(train, ev):
    # Only for smoke tests. Real mode does not use these weights, predictions, or labels.
    w = {op: 0 for op in OPS}
    for ex in train:
        key = ex["prompt"].splitlines()[-7:-1]
        for token, sign in [(ex["chosen"], 1), (ex["rejected"], -1)]:
            action = key[LETTERS.index(token)][3:]
            w[action] = w.get(action, 0) + sign
    return [
        max(LETTERS, key=lambda s: w.get(row["prompt"].splitlines()[-7 + LETTERS.index(s)][3:], 0))
        for row in ev
    ]


def train_one(rd, method, training_seed):
    from .adapter import fit_and_score

    rd = Path(rd)
    policy = read(".local/policy.json")
    c = read(rd / "config.json")
    data = rows(rd / "cases.jsonl")
    train, ev = decisions(data)
    manifest = read(rd / "manifest.json")
    if manifest["simulated"]:
        raise ValueError("refuse demo in hardware trainer")
    for name, sha in policy["hashes"].items():
        if filehash(Path(policy["model"]) / name) != sha:
            raise ValueError(f"policy file changed: {name}")
    arm = rd / "fits" / method / str(training_seed)
    opts = dict(c["adapter"], mode=method)
    if method == "critic":
        labels = {r["case_id"]: r["consensus"] for r in rows(rd / "votes.jsonl")}
    elif method == "human":
        from .labels import load_labels

        labels = load_labels(rd, data)
    else:
        labels = None
    training = [] if method == "base" else samples_for(train, method, labels)
    if method != "base" and not training:
        raise ValueError(f"{method}: no training signal")
    freeze(
        arm / "input.json", dict(sha256=digest(training), method=method, seed=training_seed, opts=opts)
    )
    with lock(".local/device.lock"):
        res = fit_and_score(
            policy["model"],
            training,
            [r["prompt"] for r in ev],
            training_seed,
            str(arm / "adapter"),
            opts,
        )
    metrics = res["metrics"]
    if any(metrics["versions"][k] != policy["versions"][k] for k in ("torch", "transformers", "peft")):
        raise RuntimeError("Policy libraries changed since preflight")
    if any(metrics[k] != policy[k] for k in ("device", "dtype")):
        raise RuntimeError("Policy device or precision changed since preflight")
    if len(res["scores"]) != len(ev):
        raise RuntimeError("missing logits")
    predictions = [
        dict(case_id=r["case_id"], logits={k: float(vals[k]) for k in LETTERS})
        for r, vals in zip(ev, res["scores"])
    ]
    save(arm / "metrics.json", res["metrics"])
    write_rows(arm / "predictions.jsonl", predictions)
    save(
        arm / "finished.json",
        dict(logits=filehash(arm / "predictions.jsonl"), metrics=filehash(arm / "metrics.json")),
    )


def train_arms(rd, c, methods):
    from .hardware import gpu_env, trainer

    for method in methods:
        for k in c["seeds"][:1] if method == "base" else c["seeds"]:
            dest = rd / "fits" / method / str(k)
            if (dest / "finished.json").exists():
                done = read(dest / "finished.json")
                if done["logits"] != filehash(dest / "predictions.jsonl") or done[
                    "metrics"
                ] != filehash(dest / "metrics.json"):
                    raise ValueError(f"checkpoint digest mismatch: {dest}")
                continue
            path = read(ROOT / ".local/policy.json")["executable"]
            log(f"Fitting/scoring {method} seed {k}")
            env = gpu_env(trainer(), training=True, python=path)
            for key in ["PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONOPTIMIZE"]:
                env.pop(key, None)
            env.update(
                PYTHONNOUSERSITE="1",
                OMP_NUM_THREADS="4",
                OPENBLAS_NUM_THREADS="2",
                HF_HUB_OFFLINE="1",
                MKL_NUM_THREADS="2",
            )
            subprocess.run(
                [str(path), "-m", "pivot.experiment", str(rd), method, str(k)], env=env, check=True
            )


def check_votes(votes, data):
    index = {v["case_id"]: v for v in votes}
    if len(index) != len(votes) or index.keys() != {r["case_id"] for r in data}:
        raise ValueError("incomplete or duplicate vote set")
    for r in data:
        v = index[r["case_id"]]
        if v["choice"] not in LETTERS or len(v["choice"]) != 1:
            raise ValueError("critic choice")
        a, b = v["pair_ab"], v["pair_ba"]
        if a not in r["pair"] or b not in r["pair"] or v["consensus"] != (a if a == b else None):
            raise ValueError("critic pair mismatch")
    for key, v in index.items():
        if key.endswith("-hint") and v["judge_gpu"] != index[key[:-5]]["judge_gpu"]:
            raise ValueError("hint and neutral assigned to different devices")
    return index


def run_analysis(rd, cases, c, simulated, methods):
    tr, ev = decisions(cases)
    diag = training_log(cases)
    vs = {} if simulated else check_votes(rows(rd / "votes.jsonl"), cases)
    if vs:
        diag.update(
            critic_train_consensus=sum(vs[r["case_id"]]["consensus"] is not None for r in tr),
            critic_total=len(vs),
            critic_order_disagreements=sum(r["consensus"] is None for r in vs.values()),
        )
    if (rd / "human.jsonl").exists() and "human" in methods:
        labels = rows(rd / "human.jsonl")
        diag.update(
            human_labels=sum(x["winner"] is not None for x in labels),
            human_seconds=sum(x["seconds"] for x in labels),
        )
    if not diag["changed_labels"]:
        diag["warning"] = "Identical supervision. The primary comparison is uninformative."
    if diag["changed_fraction"] < 0.05:
        log("Low pair disagreement. Treat the primary contrast as weakly identified.")
    save(rd / "diagnostics.json", diag)
    output = []
    for k in c["seeds"]:
        for ex in ev:
            id_ = ex["case_id"]
            available = dict(keep="keep", forecast=ex["heuristic"])
            for method, op in available.items():
                output.append(score(ex, _choice(ex, op), method, k))
            key = id_.removesuffix("-hint")
            output.append(score(ex, random.Random(seed(key, k, "random")).choice(LETTERS), "random", k))
            if vs:
                output.append(score(ex, vs[id_]["choice"], "gguf-direct", k))
        for method in methods:
            if simulated:
                letters = _fixture(samples_for(cases, method), ev)
            else:
                s = c["seeds"][0] if method == "base" else k
                path = rd / "fits" / method / str(s)
                done = read(path / "finished.json")
                if done["metrics"] != filehash(path / "metrics.json"):
                    raise ValueError("corrupt training metrics")
                if done["logits"] != filehash(path / "predictions.jsonl"):
                    raise ValueError("corrupt predictions")
                preds = rows(path / "predictions.jsonl")
                if [x["case_id"] for x in preds] != [x["case_id"] for x in ev]:
                    raise ValueError("mismatched predictions")
                if any(
                    set(x["logits"]) != set(LETTERS)
                    or not all(map(math.isfinite, x["logits"].values()))
                    for x in preds
                ):
                    raise ValueError("invalid policy logits")
                letters = [max(LETTERS, key=lambda letter: p["logits"][letter]) for p in preds]
            output.extend(score(ex, letter, method, k) for ex, letter in zip(ev, letters, strict=True))
    write_rows(rd / "results.jsonl", output)
    save(rd / "methods.json", methods)
    report(output, rd, c, simulated, diag)
    extra = rescore_confirm(output, cases, rows(rd / "confirm.jsonl"), c)
    sub = rd / "confirmation"
    sub.mkdir(exist_ok=True)
    write_rows(sub / "results.jsonl", extra)
    report(extra, sub, c, simulated, diag)
    log("pair diagnostics:", canon(diag))


def report(out, rd, c, sim, diag):
    name = (
        "SIMULATION • software test only"
        if sim
        else ("Pilot • feasibility only" if c["profile"] == "pilot" else "Study • measured replay")
    )
    run_id = rd.name
    if rd.name == "confirmation":
        run_id = rd.parent.name
        name += " • independent remeasurement"
    write_report(
        out,
        str(rd),
        dict(
            simulated=sim,
            run_id=run_id,
            primary_pair=PRIMARY,
            bootstrap=c["bootstrap"],
            seed=c["seed"],
            feedback=diag,
            title=f"PIVOT / {name}",
        ),
    )


if __name__ == "__main__":
    train_one(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
