"""Pair construction, model scheduling and frozen-prediction replay."""

import random
import statistics
from collections import defaultdict
from .common import ROOT, SLOTS, canon, digest, log, read, seed
from .design import confirm_config, validate_observations, ensure_hardware_completeness, _med
from .tasks import build, replication, confirmation, ARMS, ANCHORS
from .experiment import training_log
from .treatments import pairs_for, treatments, samples
from . import scale, diagnose, inference


def schedule(c):
    """Original task at 0.5B, then the complete mechanism study at both scales."""
    for k in c["seeds"][:3]:
        for arm in ANCHORS:
            yield "0.5B", arm, k
    for size in c["sizes"]:
        yield size, "base", 0
    for k in c["seeds"]:
        for size in c["sizes"]:
            order = list(ARMS)
            random.Random(seed("arm-order", c["seed"], k)).shuffle(order)
            for arm in order:
                yield size, arm, k

    # Independent crossover checks menu difficulty using fresh adapters and the opposite training menu.
    for k in c["seeds"]:
        for method in ("reverse_terminal", "reverse_counterfactual"):
            yield "1.5B", method, k


def verify_data(data, c, confirm=False, sim=False):
    cc = confirm_config(c) if confirm else c
    slots = SLOTS[:-1] if confirm else SLOTS
    validate_observations(data, cc, slots)
    if any(bool(r.get("simulated", False)) != sim for r in data):
        raise ValueError("mixed study provenance")
    if not sim:
        ensure_hardware_completeness(data, cc, slots)


def quality(data, extra, c, sim):
    def times(records):
        if sim:
            return {}
        a = [max(q["offset_ms"] for q in w["requests"]) for w in records]
        return dict(
            waves=len(a),
            max_start_skew_ms=max(a),
            over_5ms=sum(x > 5 for x in a),
            over_50ms=sum(x > 50 for x in a),
        )

    by = [defaultdict(list), defaultdict(list)]
    for i, group in enumerate([data, extra]):
        for w in group:
            if i or w["rep"] >= c["probe_reps"]:
                by[i][w["gpu"], w["config"], w["workload"]].append(w)
    diff = [[abs(y / x - 1.0) for x, y in zip(_med(by[0][key]), _med(v))] for key, v in by[1].items()]
    out = dict(initial=times(data), confirmation=times(extra), remeasured_cells=len(diff))
    for metric, x in zip(["throughput", "ttft"], zip(*diff)):
        out[metric] = dict(median_abs_relative=statistics.median(x), over_10pct=sum(v > 0.1 for v in x))
    return out


def _fixture(prompts, run):
    # Arbitrary six-way scores exercise all branches. Never call a model during a demo.
    return {i: [float(x) for x in bytes.fromhex(digest([run, i]))[:6]] for i in prompts}


def _readable(rows):
    return "".join(canon(x) + "\n" for x in rows)


class Work:
    def __init__(self, rd, c, data, sim):
        self.rd = rd
        self.c = c
        self.sim = sim
        verify_data(data, c, sim=sim)
        self.data = data
        self.tr, self.ev = build(data, c)
        self.reverse, _ = build(data, c, reverse_train=True)
        if {x for r in self.tr for x in r["names"]} & {x for r in self.reverse for x in r["names"]}:
            raise ValueError("training menus overlap")
        self.orig, self.rep = replication(data, c)
        self.calc = training_log(self.orig + self.rep)
        self.prompts = [{r["case_id"]: r["prompt"] for r in group} for group in [self.ev, self.rep]]
        self.pairs = pairs_for(self.tr, c)
        self.labels = {}
        self.flips = []
        for k in c["seeds"]:
            self.labels[k], fl = treatments(self.pairs, c, k)
            self.flips.append(fl)
        revpairs = pairs_for(self.reverse, c)
        self.revlabels = {k: treatments(revpairs, c, k)[0] for k in c["seeds"]}
        self.jobs = list(schedule(c))
        self.rep_opts = read(ROOT / "configs/study.json")["adapter"]

    def metadata(self, emit):
        emit("cases.jsonl", _readable(self.tr + self.ev))
        emit("replication.jsonl", _readable(self.orig + self.rep))
        emit(
            "training_pairs.jsonl",
            _readable(v for k in self.c["seeds"] for v in (dict(x, seed=k) for x in self.labels[k])),
        )
        emit("reverse_cases.jsonl", _readable(self.reverse))
        emit(
            "reverse_labels.jsonl",
            _readable(dict(v, seed=k) for k in self.c["seeds"] for v in self.revlabels[k]),
        )
        emit("flips.csv", inference.table(self.flips))
        out = dict(
            legacy=self.calc,
            extended_train=len(self.tr),
            retained=len(self.pairs),
            eval_prompts=len(self.ev),
            crossed=sum(v["strict"] * v["loose"] < 0 for v in self.pairs),
            available_magnitude=sum(v["magnitude_available"] > 0 for v in self.pairs),
            changed_objective=self.flips[0]["win_disagreements"],
            schedule=[list(x) for x in self.jobs],
        )
        emit("design.json", canon(out) + "\n")

    def score(self, job, live=False):
        sz, arm, k = job
        orig = arm in ANCHORS
        if arm.startswith("reverse_"):
            batch = samples(self.reverse, self.revlabels[k], arm[8:])
            prompts = self.prompts[0]
        else:
            batch = samples(self.orig if orig else self.tr, self.labels.get(k), arm)
            prompts = self.prompts[int(orig)]
        if self.sim:
            return _fixture(prompts, job)
        call = scale.fit if live else scale.replay
        return call(self.rd, sz, arm, k, batch, prompts, self.rep_opts if orig else self.c["adapter"])

    def train(self):
        if self.sim:
            return
        import time

        for j, job in enumerate(self.jobs, 1):
            log(f"Fit {j}/{len(self.jobs)}", *job)
            t = time.monotonic()
            self.score(job, live=True)
            log(f"Verified fit {j}/{len(self.jobs)} in {time.monotonic() - t:.0f} s")

    def analyze(self, extra, emit):
        from .dashboard import render

        verify_data(extra, self.c, True, self.sim)
        emit("measurement_quality.json", canon(quality(self.data, extra, self.c, self.sim)) + "\n")
        repc = confirmation(self.rep, extra, self.c)
        new = confirmation(self.ev, extra, self.c)
        stats = inference.Evaluation(self.ev, new)
        original = inference.Evaluation(self.rep, repc)
        controls = diagnose.baselines(self.tr, self.ev)
        for name, picks in controls.items():
            stats.add("rule", name, 0, picks)
        for obj in [stats, original]:
            for name, op in [
                ("keep", "keep"),
                ("always_ask", "ask"),
                ("probe1", "probe1"),
                ("forecast", None),
            ]:
                obj.add("rule", name, 0, {i: op or r["heuristic"] for i, r in obj.obs.items()})
        for job in self.jobs:
            out = self.score(job)
            obj = original if job[1] in ANCHORS else stats
            obj.add(*job, out)
        stats.blockdata.extend(original.blockdata)
        stats.ranks.extend(original.ranks)
        stats.behavior.extend(original.behavior)
        summary, contrasts, costs = inference.analyze(stats, self.c)
        # Reverse policies train only on menu B. Keep their rows separate so no B-trained policy
        # appears as a held-out policy on B in the main tables.
        emit(
            "crossover.csv",
            inference.table(
                [
                    dict(
                        r,
                        evaluation_menu="A" if r["menu"] == "seen" else "B",
                        training_menu="B" if r["method"].startswith("reverse_") else "A",
                    )
                    for r in summary
                    if r["size"] == "1.5B"
                    and r["method"].removeprefix("reverse_") in ("terminal", "counterfactual")
                ]
            ),
        )
        summary = [r for r in summary if not r["method"].startswith("reverse_")]
        costs = [r for r in costs if not r["method"].startswith("reverse_")]
        diag = diagnose.diagnostics(self.ev + new + self.rep + repc)
        for name, records in [
            ("summary", summary),
            ("contrasts", contrasts),
            ("costs", costs),
            ("by_block_seed", stats.blockdata),
            ("cost_blocks", stats.price_rows),
            ("price_response", stats.rates),
            ("conflict_pairs", stats.ranks),
            ("actions", stats.behavior),
            ("information", diag),
        ]:
            emit(name + ".csv", inference.table(records))
        emit("report.html", render(summary, contrasts, costs, self.flips, self.sim))
        return next(r for r in contrasts if r["primary"])
