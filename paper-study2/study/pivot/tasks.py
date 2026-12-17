"""PIVOT 2. Core simulator, fixed design and fresh hold-outs. No model imports."""

import itertools
import random
from collections import Counter, defaultdict
from . import layout
from .common import ROOT, read, seed
from .design import OPS, LETTERS, build_cases, validate, validate_observations, _med, confirm_config

ARMS = ("terminal", "counterfactual", "random", "margin", "composition", "win")
ANCHORS = ("rep_terminal", "rep_counterfactual")
PRICES = (
    "center",
    "ask_low",
    "ask_high",
    "probe_low",
    "probe_high",
    "low_low",
    "low_high",
    "high_low",
    "high_high",
)
ORDER = ((1, 1), (0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (0, 2), (2, 0), (2, 2))


def config(demo=False):
    c = read(ROOT / "configs/followup.json")
    if demo:
        c.update(
            profile="demo",
            blocks=[next(b for b in c["blocks"] if b["split"] == "train")]
            + [b for b in c["blocks"] if b["split"] == "test"][:3],
            seeds=[101, 202],
            bootstrap=128,
        )
    check(c)
    return c


def check(c):
    validate(c)
    prior = [read(ROOT / ("configs/" + n + ".json")) for n in ("pilot", "study")]
    used = {tuple(w[k]) for f in prior for w in f["blocks"] for k in ("preview", "target")}
    if any(tuple(b[k]) in used for b in c["blocks"] for k in ("preview", "target")):
        raise ValueError("shape reused from preliminary study")
    m = c["configs"]
    if (
        len(m) != 12
        or m[:6] != prior[1]["configs"]
        or len(set((q["batch"], q["ubatch"], q["lanes"]) for q in m)) != 12
    ):
        raise ValueError("leaking or changed configurations")
    for k in ("batch", "ubatch", "lanes"):
        if Counter(q[k] for q in m[:6]) != Counter(q[k] for q in m[6:]):
            raise ValueError("unbalanced menu")
    if [q["lanes"] for q in m[:6]] != [q["lanes"] for q in m[6:]]:
        raise ValueError("lanes unmatched")
    if (
        0.5 in c["priors"]
        or c["eval_prices"][0][1] != c["ask_cost"]
        or c["eval_prices"][1][1] != c["probe_cost"]
    ):
        raise ValueError("invalid probabilities/prices")


def _tables(data):
    buckets = defaultdict(list)
    for r in data:
        buckets[r["gpu"], r["workload"], r["config"]].append(r)
    return buckets


def _worlds(r, audit, picks):
    # picks[z][op] is the immutable deployment decided from pre-audit evidence.
    f = r["features"]
    out = []
    for z, limit in enumerate(f["limits"]):
        fits = [
            lat <= limit * audit[0][1]
            and not (z == 0 and r["regime"] == "capacity" and f["settings"][j][2] > f["settings"][0][2])
            for j, (_, lat) in enumerate(audit)
        ]
        best = max(v[0] for ok, v in zip(fits, audit) if ok)
        w = {}
        for a in OPS:
            j = picks[z][a]
            speed, lat = audit[j]
            fee = r["ask_cost"] if a == "ask" else r["probe_cost"] if a.startswith("probe") else 0.0
            w[a] = dict(
                picked=r["names"][j],
                reward=max(0.0, (speed / best if fits[j] else 0.0) - fee),
                violation=not fits[j],
                throughput=speed,
                cost=fee,
                ttft_ms=lat,
                best_throughput=best,
            )
        out.append(w)
    return dict(
        r,
        worlds=out,
        expected={a: r["p"] * out[0][a]["reward"] + (1 - r["p"]) * out[1][a]["reward"] for a in OPS},
    )


def _decide(r, probe):
    f = r["features"]

    def value(j, table, p):
        rate, lat = table[j]
        strict = lat <= f["limits"][0] * table[0][1] and (
            r["regime"] != "capacity" or f["settings"][j][2] <= f["settings"][0][2]
        )
        loose = lat <= f["limits"][1] * table[0][1]
        return rate * (p * strict + (1 - p) * loose)

    pre = f["preview"]

    def best(p):
        return max(range(3), key=lambda j: value(j, pre, p))

    picks = []
    for z in (0, 1):
        q = dict(keep=0, ship1=1, ship2=2, ask=best(1.0 - z))
        for j in (1, 2):
            q["probe" + str(j)] = j if value(j, probe, r["p"]) > probe[0][0] else 0
        picks.append(q)
    return OPS[best(r["p"])], picks


def _prompt(r):
    f = r["features"]
    hdr = (
        "In strict mode a deployment also cannot exceed current slots."
        if r["regime"] == "capacity"
        else "Neither mode limits the number of slots."
    )
    options = ["Keep current", "Deploy 1", "Deploy 2", "Test 1", "Test 2", "Ask"]
    return "\n".join(
        [
            "Select one inference deployment action. Maximize expected utility.",
            f"GPU {r['family']}. Preview and target [prompt tokens, output tokens, clients]: {f['shapes']}.",
            "Settings [batch, microbatch, slots], preview [tokens/s, worst time to first token in ms]:",
            *[
                f"{s} {f['settings'][j]} {f['preview'][j]}"
                for j, s in enumerate(("Current", "Option 1", "Option 2"))
            ],
            f"Current on target {f['current']}. Other target outcomes unknown.",
            f"Target time to first token must be within {f['limits'][0]}x current in strict mode ({r['p']:.0%}), otherwise {f['limits'][1]}x. {hdr}",
            "Utility = rate / best feasible rate or zero for violation. Subtract fee, floor at zero.",
            f"Ask fee {r['ask_cost']:.1%}: learn mode and use fastest feasible preview setting.",
            f"Test fee {r['probe_cost']:.1%}: use a target sample. Switch only if sampled rate times feasibility probability beats current rate.",
            *[k + ". " + options[OPS.index(r["mapping"][k])] for k in LETTERS],
            "Return one letter only.",
        ]
    )


def _episode(r, probe, audit):
    heuristic, picks = _decide(r, probe)
    return _worlds(dict(r, heuristic=heuristic, prompt=_prompt(r)), audit, picks)


def _round(v):
    return [round(x, 2) for x in v]


def build(data, c, *, reverse_train=False):
    check(c)
    validate_observations(data, c)
    tab = _tables(data)
    train, ev = [], []
    devices = layout.all_ids(c)
    transfer = set(layout.transfer_ids(c))
    order_test = [b["name"] for b in c["blocks"] if b["split"] == "test"]
    random.Random(seed(c["seed"], "sweep")).shuffle(order_test)
    for b in c["blocks"]:
        if reverse_train and b["split"] != "train":
            continue
        for index, g in enumerate(devices):
            training = b["split"] == "train"
            if training and g in transfer:
                continue
            split = "train" if training else "transfer" if g in transfer else "test"
            group = [b["name"], g]
            rng = random.Random(seed(c["seed"], "schedule", *group))
            # One choice per lane count, balanced assignment of current lane and settings.
            # Configurations are matched by slot count across the two menus.
            combos = list(itertools.product([0, 3], [1, 5], [2, 4]))
            rng.shuffle(combos)
            priors = c["priors"] * 2
            for i in (0, 4):
                priors[i : i + 4] = rng.sample(c["priors"], 4)
            price_idx = (
                None
                if training
                else priors[:4].index(c["priors"][(order_test.index(b["name"]) + index) % 4])
            )
            order = list(itertools.permutations((0, 1, 2)))
            rng.shuffle(order)
            names = [q["name"] for q in c["configs"]]
            met = {}
            start = 6 if reverse_train else 0
            for name in names[start : start + 6] if training else names:
                v = tab[g, b["name"] + "-target", name]
                met[name] = (
                    _round(_med(tab[g, b["name"] + "-preview", name])),
                    _med([w for w in v if w["rep"] < c["probe_reps"]]),
                    _med([w for w in v if w["rep"] >= c["probe_reps"]]),
                )
            for i in range(c["cases_per_cell"] if training else 4):
                key = f"{b['name']}-{g}-{i}"
                p = priors[i]
                state = (
                    None
                    if training
                    else int(random.Random(seed(c["seed"], "operator", key)).random() >= p)
                )
                mapping = rng.sample(OPS, 6)
                tri = [combos[i][k] for k in order[i % 6]]
                prices = [rng.choice(v) for v in c["train_prices"]]
                for offset, menu in [(start, "seen")] if training else [(0, "seen"), (6, "unseen")]:
                    qs = [c["configs"][offset + j] for j in tri]
                    nm = [q["name"] for q in qs]
                    previews, probe, audit = zip(*(met[n] for n in nm))
                    f = dict(
                        preview=list(previews),
                        current=_round(probe[0]),
                        shapes=[b["preview"], b["target"]],
                        settings=[[q[k] for k in ("batch", "ubatch", "lanes")] for q in qs],
                        limits=c["limits"],
                    )
                    for regime in ("latency", "capacity"):
                        base = f"{key}-{menu}-{regime}"
                        r = dict(
                            block=b["name"],
                            gpu=g,
                            split=split,
                            regime=regime,
                            family=layout.family(c, g),
                            menu=menu,
                            names=nm,
                            p=p,
                            state=state,
                            features=f,
                            group=base,
                            unit=key,
                        )
                        if training:
                            train.append(
                                _episode(
                                    dict(
                                        r,
                                        case_id=base,
                                        price="train",
                                        mapping=dict(zip(LETTERS, mapping)),
                                        ask_cost=prices[0],
                                        probe_cost=prices[1],
                                    ),
                                    probe,
                                    audit,
                                )
                            )
                        else:
                            variants = ["center", "remap"] + (
                                list(PRICES[1:]) if i == price_idx else []
                            )
                            for price in variants:
                                ap, bp = ORDER[PRICES.index(price if price != "remap" else "center")]
                                act = mapping[3:] + mapping[:3] if price == "remap" else mapping
                                ev.append(
                                    _episode(
                                        dict(
                                            r,
                                            case_id=base + "-" + price,
                                            price=price,
                                            mapping=dict(zip(LETTERS, act)),
                                            ask_cost=c["eval_prices"][0][ap],
                                            probe_cost=c["eval_prices"][1][bp],
                                        ),
                                        probe,
                                        audit,
                                    )
                                )
    return train, ev


def replication(data, c):
    # Independent replication set. Exactly the legacy task generator, including state sampling.
    old = dict(c, configs=c["configs"][:6])
    valid = {q["name"] for q in old["configs"]}
    cases = build_cases([w for w in data if w["config"] in valid], old)
    tr, ev = [], []
    for r in cases:
        if r["kind"] != "neutral":
            continue
        r.update(
            price="center",
            menu="seen",
            regime="original",
            group=r["case_id"],
            unit=r["case_id"],
            ask_cost=c["ask_cost"],
            probe_cost=c["probe_cost"],
        )
        q = {x["name"]: x for x in old["configs"]}
        r["features"] = dict(
            limits=c["limits"],
            settings=[[q[n][k] for k in ("batch", "ubatch", "lanes")] for n in r["names"]],
        )
        (tr if r["split"] == "train" else ev).append(r)
    return tr, ev


def confirmation(ev, extra, c):
    validate_observations(extra, confirm_config(c))
    tab = {k: _med(w) for k, w in _tables(extra).items()}
    new = []
    for r in ev:
        if r["split"] != "test":
            continue
        audit = [tab[r["gpu"], r["block"] + "-target", n] for n in r["names"]]
        picks = [{a: r["names"].index(w[a]["picked"]) for a in OPS} for w in r["worlds"]]
        new.append(_worlds(dict(r, split="confirmation"), audit, picks))
    return new
