"""Deterministic, self-contained PIVOT 2 reader. All estimates come from the paired analysis."""

from __future__ import annotations

import math
from html import escape
from statistics import fmean

_STYLE = """
:root{color-scheme:light;--ink:#162e3c;--dim:#4c6470;--teal:#00665d;--warm:#994722;
--line:#d6e0e1;--tint:#e6f5f0;--paper:#fff;--mist:#f3f6f6;}
*{box-sizing:border-box}html{scroll-padding-top:1rem}
body{margin:0;background:var(--mist);color:var(--ink);font:16px/1.48 system-ui,sans-serif}
.wrap{max-width:1100px;margin:auto;padding:0 24px}
header{padding:22px 0 28px;background:var(--ink);color:#fff;border-bottom:4px solid #3ab79e}
.logo,.kicker{font-size:.77rem;font-weight:760;letter-spacing:.11em;text-transform:uppercase}
.logo{display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;color:#90dfca}
h1,h2,h3,p{margin:0}h1,h2{font-family:Georgia,serif;letter-spacing:-.024em;line-height:1.16}
h1{font-size:clamp(2rem,5vw,3rem);font-weight:500;margin:20px 0 10px}header p{max-width:78ch;color:#e3eff1}
.demo{background:#ffe7bb;color:#663114;font-weight:700;padding:10px 15px;text-align:center}
nav{display:flex;gap:8px 25px;flex-wrap:wrap;padding:18px 0 0}
a{color:var(--teal);text-underline-offset:4px;font-weight:650;font-size:.88rem}
section{margin:20px 0;padding:clamp(14px,3vw,30px);background:var(--paper);border:1px solid var(--line);border-radius:12px}
h2{font-size:clamp(1.42rem,3vw,2rem);font-weight:600;margin:6px 0 12px}
h3{font-size:1.04rem;margin-top:22px}
.kicker{color:var(--teal)}
p{max-width:86ch}p+p{margin-top:10px}
.small,small{font-size:.86rem;color:var(--dim)}small{display:block;font-weight:450}
.lead{font-size:1.08rem}
.notice{margin-top:14px;padding:14px 16px;background:var(--tint);border-left:4px solid var(--teal);max-width:none}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:16px 0}
.card{background:var(--mist);padding:14px;border-radius:6px}
.card strong{display:block;font-size:1.78rem;line-height:1.3;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.card:first-child{color:var(--teal);background:var(--tint)}
.scroll{margin:12px 0;overflow-x:auto;scrollbar-color:#9cb8ba transparent}
table{font-size:.88rem;width:100%;border-spacing:0;border-collapse:collapse;font-variant-numeric:tabular-nums}
caption{text-align:left;color:var(--dim);font-size:.86rem;padding:0 0 9px}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);white-space:nowrap;text-align:right}
th{font-weight:650}th:first-child{text-align:left}thead th{background:var(--mist);color:var(--dim);font-size:.81rem}
tbody tr:hover{background:var(--mist)}tr.focus{background:var(--tint)}
svg{display:block;width:100%;height:24px;min-width:160px}
th.axis{width:31%;text-align:center}
.key{display:flex;justify-content:space-between;font-size:.75rem;gap:.75em}
details{margin:14px 0 0;border-top:1px solid var(--line);padding:10px 0 0}
summary{color:var(--teal);font-weight:650;cursor:pointer;font-size:.91rem}
:focus-visible{outline:3px solid #d86b15;outline-offset:-2px}
footer{padding:0 0 32px}
@media(max-width:700px){.wrap{padding:0 10px}.cards{grid-template-columns:1fr;gap:7px}
.card{padding:10px 14px}.card strong{font-size:1.35rem}.card small{display:inline}body{font-size:15px}
th,td{padding:8px 7px}nav{gap:7px 16px}.scroll{background:linear-gradient(to left,#dce5e6,transparent 10px)}
tbody th{position:sticky;left:0;background:var(--paper)}tr.focus th{background:var(--tint)}}
@media print{body{background:white;font-size:10pt}section{border:none;border-top:1px solid #aaa;margin:12px 0;padding:9px 0}
header{background:#fff;color:var(--ink);padding:2px 0 12px}header p,.logo{color:var(--ink)}
.wrap{padding:0}h1{font-size:24pt}h2{font-size:17pt}nav,footer{display:none}
th,td,thead th{font-size:8pt;padding:4px}tr,.cards,svg{break-inside:avoid}h2,h3,.kicker{break-after:avoid}
.scroll{overflow:visible}svg{min-width:90px}details:not([open]){display:none}}
"""

_NAMES = {
    "counterfactual": "Expected utility",
    "terminal": "Sampled outcome",
    "random": "Random flips",
    "margin": "Gap-matched flips",
    "composition": "Composition-matched flips",
    "win": "Win probability",
    "base": "Frozen checkpoint",
    "rep_counterfactual": "Original · expected utility",
    "rep_terminal": "Original · sampled outcome",
    "forecast": "Forecast",
    "always_ask": "Always ask",
    "probe1": "Always test option 1",
    "preview_voi": "Preview value of information",
    "keep": "Always keep",
    "ridge": "Ridge regression",
}
_SPLITS = {
    "test": "Primary devices",
    "confirmation": "Repeat measurements",
    "transfer": "Held-out devices",
}
_RULE = "rule"
_CF = "counterfactual"
_TERM = "terminal"


def _num(v):
    x = float(v)
    if not math.isfinite(x):
        raise ValueError("Nonfinite dashboard value")
    return x


def _rate(v):
    return "—" if v is None else f"{100 * _num(v):.1f}%"


def _pt(v, sign=True):
    if v is None:
        return "—"
    n = _num(v) * 100
    if abs(n) < 0.005:
        return "0.00"
    return (f"{n:+.2f}" if sign else f"{n:.2f}").replace("-", "−")


def _diff(v):
    return _pt(v) + " points"


def _name(v):
    return escape(str(_NAMES.get(v, v)))


def _tag(s, title):
    return f'<section id="{s}"><div class="kicker">{escape(title)}</div>'


def _tr(label, *fields, focus=False):
    return (
        ('<tr class="focus">' if focus else "<tr>")
        + f'<th scope="row">{label}</th>'
        + "".join(f"<td>{x}</td>" for x in fields)
        + "</tr>"
    )


def _table(caption, labels, body, axis=None):
    h = "".join(
        '<th scope="col"' + (' class="axis"' if i == axis else "") + f">{label}</th>"
        for i, label in enumerate(labels)
    )
    c = escape(caption)
    return (
        f'<div class="scroll" tabindex="0" role="region" aria-label="{c}">'
        f"<table><caption>{c}</caption><thead><tr>{h}</tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def _forest(items, caption, title="Comparison"):
    """Shared symmetric scale within each plot. Text provides the same data without color."""
    items = [(label, r) for label, r in items if r is not None]
    if not items:
        return '<p class="small">No paired estimates available for this slice.</p>'
    extent = max(
        abs(_num(r[k])) for _, r in items for k in ("lo", "hi", "estimate") if r.get(k) is not None
    )
    limit = max(0.01, math.ceil(extent * 100) / 100)

    def mark(r):
        def pos(v):
            return 105 + 97 * _num(v) / limit

        color = "#00665d" if r["estimate"] <= 0 else "#994722"
        bar = ""
        if r.get("lo") is not None and r.get("hi") is not None:
            a, b = pos(r["lo"]), pos(r["hi"])
            bar = f'<path d="M{a:.2f} 6v12m0 -6H{b:.2f}m0 -6v12" stroke="{color}" stroke-width="2" fill="none"/>'
        return (
            '<svg viewBox="0 0 210 24" preserveAspectRatio="none" aria-hidden="true" focusable="false">'
            '<path d="M8 12H202" stroke="#d6e0e1"/><path d="M105 0v24" stroke="#657b80" stroke-dasharray="2 2"/>'
            f'{bar}<rect x="{pos(r["estimate"]) - 3:.2f}" y="8" width="6" height="8" fill="{color}"/></svg>'
        )

    key = f'<div class="key"><span>−{limit * 100:.0f}</span><span>0</span><span>+{limit * 100:.0f}</span></div>'
    return _table(
        caption,
        [title, "Δ points", "95% interval", key, "Seed range"],
        [
            _tr(
                name,
                f"<b>{_pt(r['estimate'])}</b>",
                f"{_pt(r.get('lo'))} to {_pt(r.get('hi'))}",
                mark(r),
                f"{_pt(r.get('seed_min'))} to {_pt(r.get('seed_max'))}",
            )
            for name, r in items
        ],
        axis=3,
    )


def _regrets(rows, caption):
    top = max(0.01, max(r["expected_regret"] for r in rows))

    def bar(v):
        return (
            '<svg viewBox="0 0 200 24" preserveAspectRatio="none" aria-hidden="true" focusable="false">'
            f'<rect x="0" y="7" width="{200 * _num(v) / top:.2f}" height="10" rx="2" fill="#19756b"/></svg>'
        )

    return _table(
        caption,
        ["Policy", "Regret", "Lower is better", "Ask", "Test", "Deploy", "Keep"],
        (
            _tr(
                _name(r["method"]),
                _pt(r["expected_regret"], False),
                bar(r["expected_regret"]),
                *[_rate(r[k]) for k in ("ask", "probe", "ship", "keep")],
                focus=r["method"] == _CF,
            )
            for r in sorted(rows, key=lambda x: (x["expected_regret"], x["method"]))
        ),
        axis=2,
    )


def _rates(rows, caption):
    return _table(
        caption,
        ["Policy", "Expected", "Sampled", "Violations", "Assignment gain", "Action flip", "Logit tie"],
        (
            _tr(
                _name(r["method"]),
                _pt(r["expected_regret"], False),
                _pt(r["regret"], False),
                _rate(r["violation"]),
                _pt(r["assignment_gain"]),
                _rate(r["remap_flip"]),
                _rate(r["tie"]),
                focus=r["method"] == _CF,
            )
            for r in sorted(rows, key=lambda x: (x["expected_regret"], x["method"]))
        ),
    )


def _cost_table(rows):
    rows = sorted(rows, key=lambda r: (r["ask_cost"], r["probe_cost"]))
    return _table(
        "The same decisions at nine price combinations. Gain is relative to keeping each default-price action.",
        ["Ask fee", "Test fee", "Ask rate", "Test rate", "Expected regret", "Adaptation gain"],
        (
            _tr(
                _rate(r["ask_cost"]),
                _rate(r["probe_cost"]),
                _rate(r["ask"]),
                _rate(r["probe"]),
                _pt(r["expected_regret"], False),
                _pt(r["adaptation_gain"]),
                focus=(r["ask_cost"] == 0.015 and r["probe_cost"] == 0.04),
            )
            for r in rows
        ),
    )


def _cost_lines(rows):
    lines = []
    for method in (_CF, _TERM, "win", "ridge"):
        s = {(r["ask_cost"], r["probe_cost"]): r for r in rows if r["method"] == method}
        if len(s) != 9:
            continue
        for k, vals in (
            ("ask", [(0, 0.04), (0.015, 0.04), (0.16, 0.04)]),
            ("probe", [(0.015, 0), (0.015, 0.04), (0.015, 0.16)]),
        ):
            if any(key not in s for key in vals):
                continue
            values = [s[key][k] for key in vals]
            lines.append(
                _tr(
                    _name(method),
                    "Ask" if k == "ask" else "Test",
                    *map(_rate, values),
                    _pt(values[2] - values[0]),
                )
            )
    if not lines:
        return ""
    return _table(
        "Action rate as its own fee rises. The other fee stays at its default.",
        ["Policy", "Action", "Free", "Default", "16% fee", "Δ points, 16% − free"],
        lines,
    )


def _index(data, keys):
    out = {}
    for x in data:
        k = tuple(x[t] for t in keys)
        if k in out:
            raise ValueError(f"Duplicate report row {k}")
        out[k] = x
    return out


def render(summary, contrasts, costs, flips, simulated):
    """Return a complete offline HTML document; the caller owns filesystem I/O."""
    dims = ("split", "regime", "menu", "size")
    stats = _index(summary, (*dims, "method"))
    delta = _index(contrasts, (*dims, "id", "metric"))
    signal = [dict(r) for r in sorted(flips, key=lambda r: int(r["seed"]))]

    def contrast(
        name="counterfactual-terminal",
        size="1.5B",
        menu="unseen",
        regime="capacity",
        split="test",
        metric="expected_regret",
    ):
        return delta.get((split, regime, menu, size, name, metric))

    def slice_for(split="test", regime="capacity", menu="unseen", size="1.5B"):
        return [r for k, r in stats.items() if k[:3] == (split, regime, menu) and k[3] in (size, _RULE)]

    def main_row(method):
        return stats["test", "capacity", "unseen", "1.5B", method]

    main = contrast()
    if not main or not signal:
        raise ValueError("Missing primary estimate or training diagnostics")
    focus = slice_for()
    treatment = main_row(_CF)
    terminal = main_row(_TERM)
    gain = treatment["assignment_gain"] - terminal["assignment_gain"]
    diff = main["estimate"]
    mix = diff + gain
    ci = ""
    if main.get("lo") is not None and main.get("hi") is not None:
        ci = f"95% block interval {_pt(main['lo'])} to {_pt(main['hi'])}"

    def card(title, value, note):
        return (
            f'<div class="card"><span>{title}</span><strong>{value}</strong><small>{note}</small></div>'
        )

    html = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"/>',
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>',
        "<title>PIVOT 2 · "
        + ("SIMULATED DATA · " if simulated else "")
        + "Deployment decisions</title>",
        "<style>" + _STYLE + "</style></head><body>",
    ]
    add = html.append
    if simulated:
        add(
            '<div class="demo">SIMULATED DATA · Pipeline demonstration only. All displayed effects are artificial.</div>'
        )
    add(
        '<header><div class="wrap"><div class="logo"><span>PIVOT 2 &#160; / &#160; Deployment decisions</span>'
        f"<span>{int(main['blocks'])} test blocks &#160; · &#160; {int(main['n_seeds'])} paired seeds</span></div>"
        "<h1>When does it pay to ask or test?</h1>"
        "<p>A decision policy can keep a server setting, deploy one of two alternatives, test one, or ask which limit applies. "
        'The experiment changes how preference labels rank those choices.</p></div></header><main class="wrap">'
    )
    nav = (
        ("overall", "Main result"),
        ("labels", "01  Labels"),
        ("fees", "02  Fees"),
        ("scale", "03  Size"),
        ("menus", "04  Transfer"),
        ("wins", "05  Payoffs"),
        ("behavior", "Behavior"),
        ("tables", "Tables"),
    )
    add(
        '<nav aria-label="Report sections">'
        + "".join(f'<a href="#{id_}">{title}</a>' for id_, title in nav)
        + "</nav>"
    )
    add(_tag("overall", "Primary comparison   /   Primary devices · 1.5B · New configurations"))
    direction = "lower" if diff < 0 else "higher"
    outcome = (
        f"training on expected utility gives <b>{direction} average regret</b> than "
        "training on one sampled outcome."
        if abs(diff) >= 0.00005
        else "the two policies have the same expected regret to two decimal places in points."
    )
    add(
        "<h2>What changes when labels use both outcomes?</h2>"
        f'<p class="lead">On {int(treatment["n"]):,} matched decisions, {outcome}</p>'
    )
    add(
        '<div class="cards">'
        + card("Paired difference", _diff(diff), ci)
        + card(
            "Expected utility labels",
            _pt(treatment["expected_regret"], False),
            "Expected regret · lower is better",
        )
        + card(
            "Sampled outcome labels",
            _pt(terminal["expected_regret"], False),
            "Expected regret · lower is better",
        )
        + "</div>"
    )
    if main.get("lo") is not None and main["lo"] <= 0 <= main["hi"]:
        add(
            "<p><b>The interval includes zero.</b> Resampling workload blocks does not resolve the direction of this effect.</p>"
        )
    if main.get("crossed_lo") is not None:
        add(
            f"<p>Resampling training seeds as well as workloads gives a sensitivity range of "
            f"<b>{_pt(main['crossed_lo'])} to {_pt(main['crossed_hi'])}</b> points. "
            "The small number of training seeds limits precision.</p>"
        )
    if {"negative_blocks", "negative_seeds", "loo_min", "loo_max"} <= set(main):
        add(
            f"<p>Expected utility training has lower regret in <b>{int(main['negative_blocks'])}/{int(main['blocks'])}</b> workload blocks "
            f"and <b>{int(main['negative_seeds'])}/{int(main['n_seeds'])}</b> paired seeds. Leaving out one block at a time gives "
            f"differences from {_pt(main['loo_min'])} to {_pt(main['loo_max'])} points.</p>"
        )
    add(
        "<p>In strict mode, latency may increase by at most 5% and the slot count cannot rise. In the other mode, latency may double and the slot cap is lifted. "
        "The main comparison uses new combinations of settings, with a 1.5% fee to ask and a 4% fee to test.</p>"
        '<p class="small">Regret in points equals 100 × (1 − normalized utility after fees). '
        "Expected regret averages over both possible operator states. Negative regret differences favor expected utility training. "
        "Intervals resample whole workload blocks in pairs. The seed range shows how much the estimate varies across training runs.</p>"
    )
    if simulated:
        add(
            '<p class="notice">These are generated test cases. Use a completed hardware study for scientific interpretation.</p>'
        )
    else:
        add(
            '<p class="notice">Serving performance comes from measured GPU workloads. Operator states, their probabilities, fees and '
            "capacity rules are simulated. Fixed rules determine deployment after asking or testing.</p>"
        )
    core = [
        r
        for r in focus
        if r["method"] in (_CF, _TERM, "ridge", "forecast", "always_ask", "preview_voi", "base", "keep")
    ]
    add(
        _regrets(
            core,
            "Policy performance at the default fees. Action rates show how often each policy uses each strategy.",
        )
    )
    candidates = [r for r in core if r["size"] == _RULE]
    if candidates:
        best = min(candidates, key=lambda r: (r["expected_regret"], r["method"]))
        add(
            '<p class="small">The lowest observed regret among the displayed rules and tabular controls is '
            f"<b>{_pt(best['expected_regret'], False)}</b> for <b>{_name(best['method'])}</b>. "
            "The highlighted row identifies the expected utility policy regardless of rank.</p>"
        )
    add(
        "<details><summary>How do the learned choices compare with simpler controls?</summary>"
        '<p class="small">Forecast ranks preview throughput weighted by feasibility. Preview value of information also permits asking. '
        "Ridge regression uses numerical features and full payoff tables from training cases. It receives richer feedback than either label arm.</p>"
    )
    add(
        _forest(
            [
                (_name(m), contrast(_CF + "-" + m))
                for m in ("forecast", "always_ask", "preview_voi", "ridge", "keep")
            ],
            "Expected utility policy minus each control, in expected regret points.",
            "Compared with",
        )
    )
    add("</details></section>")

    add(_tag("labels", "01   /   Label placement"))
    add(
        "<h2>Does it matter which pairs change winners?</h2>"
        "<p>Each control starts with the sampled labels and reverses exactly as many as expected utility changes. "
        "The controls move those reversals at random, within bins of utility differences, or within the same "
        "constraint regime and ordered pair of winning and losing actions.</p>"
    )
    add(
        _forest(
            [(_name(m), contrast(_CF + "-" + m)) for m in (_TERM, "random", "margin", "composition")],
            "Expected utility minus each control, in expected regret points. Negative values favor the first policy.",
            "Compared with",
        )
    )
    add(
        _table(
            "Training pairs by seed. Moved counts show how many of the original flips each control relocates.",
            ["Seed", "Pairs", "Labels changed", "Random moved", "Gap moved", "Composition moved"],
            (
                _tr(
                    str(int(r["seed"])),
                    *[
                        f"{int(r[k]):,}"
                        for k in ("n", "flips", "random_moved", "margin_moved", "composition_moved")
                    ],
                )
                for r in signal
            ),
        )
    )
    if any(
        int(r[k]) == 0
        for r in signal
        for k in ("flips", "random_moved", "margin_moved", "composition_moved")
    ):
        add(
            '<p class="notice">At least one seed or control has no relocated labels. Matching predictions in an unchanged arm cannot establish equivalence.</p>'
        )
    add(
        '<p class="small">Few relocated labels leave little leverage to identify an effect. The composition control preserves how many times each action wins within each regime.</p></section>'
    )

    add(_tag("fees", "02   /   Information costs"))
    add(
        "<h2>Does the policy respond to changing fees?</h2>"
        "<p>Each row reuses the same selected tasks. Only the displayed costs change. "
        "A positive adaptation gain means the new choice improved expected utility over retaining the default-price choice and charging the new fee.</p>"
    )
    grid = [
        r
        for r in costs
        if (r["split"], r["regime"], r["menu"]) == ("test", "capacity", "unseen")
        and r["size"] in ("1.5B", _RULE)
    ]
    add(_cost_lines(grid))
    active = [r for r in grid if r["method"] == _CF]
    noncenter = [r for r in active if (r["ask_cost"], r["probe_cost"]) != (0.015, 0.04)]
    if len(active) == 9 and len(noncenter) == 8:
        avg = fmean(r["adaptation_gain"] for r in noncenter)
        add(
            f'<p class="notice">Across the eight nondefault price combinations, the 1.5B expected utility policy has a '
            f"mean adaptation gain of <b>{_diff(avg)}</b>. A lower purchase rate alone does not show that decisions improved.</p>"
        )
        if contrast("price_interaction", metric="adaptation_gain"):
            add(
                _forest(
                    [
                        (_name(m), contrast(m + "-price_adaptation", metric="adaptation_gain"))
                        for m in (_CF, _TERM, "win")
                    ]
                    + [
                        (
                            "Expected minus sampled",
                            contrast("price_interaction", metric="adaptation_gain"),
                        )
                    ],
                    "Mean utility gained by adapting across the eight changed prices. Positive is better. The final row compares gains.",
                    "Label rule",
                )
            )
        add("<h3>Expected utility policy · 1.5B</h3>")
        add(_cost_table(active))
    else:
        add('<p class="notice">Incomplete cost grid. No cross-price conclusion is available.</p>')
    add(
        '<p class="small">The default-price row here uses the matched price subset. The main result uses all default-price cases.</p>'
    )
    add("<details><summary>How stable are the price effects?</summary>")
    add(
        _forest(
            [
                (_name(m) + " · " + label, contrast(m + "-" + key + "_high-low", metric=key))
                for m in (_CF, _TERM)
                for key, label in [("ask", "ask"), ("probe", "test")]
            ],
            "Change in purchase rate in percentage points from free to 16%. A negative value means the action becomes less frequent.",
            "Policy and action",
        )
    )
    add(
        _forest(
            [
                (_name(m) + " · " + label, contrast(m + "-" + key + "_high", metric="adaptation_gain"))
                for m in (_CF, _TERM)
                for key, label in [("ask", "ask"), ("probe", "test")]
            ],
            "Adaptation gain in utility points when one price rises to 16% and the other stays at its default. Positive is better.",
            "Policy and fee raised",
        )
    )
    add("</details></section>")

    add(_tag("scale", "03   /   Model size"))
    add("<h2>Does the training effect carry across checkpoints?</h2>")
    add(
        _forest(
            [(s, contrast(size=s)) for s in ("0.5B", "1.5B")]
            + [("1.5B minus 0.5B", contrast("size_interaction", size="both"))],
            "Paired differences on new configurations with the slot cap. The final row subtracts the smaller model’s effect.",
            "Qwen2.5",
        )
    )
    add(
        '<p class="small">Negative interaction estimates mean the comparison favors expected utility training more at 1.5B. '
        "These two checkpoints from one family cannot establish a scaling law.</p></section>"
    )

    add(_tag("menus", "04   /   Configuration transfer"))
    add(
        "<h2>What happens on unfamiliar configurations?</h2>"
        "<p>The new settings recombine batch size, microbatch size and slots. Each individual setting value appears during training. "
        "A positive new-minus-seen difference means the expected utility advantage shrinks or its disadvantage grows.</p>"
    )
    add(
        _forest(
            [
                ("Seen combinations", contrast(menu="seen")),
                ("New combinations", main),
                ("New minus seen", contrast("menu_interaction", menu="both")),
            ],
            "Primary devices · 1.5B · Strict users have a slot cap. Each point is a difference in expected regret.",
            "Configuration set",
        )
    )
    add(
        _forest(
            [(_name(m), contrast(m + "_unseen-seen", menu="both")) for m in (_CF, _TERM)],
            "New minus seen combinations, within policy. Positive values mean higher regret on the new menu.",
            "Policy",
        )
    )
    if contrast("counterfactual_crossover", menu="both"):
        add("<h3>What if we reverse the training menus?</h3>")
        add(
            "<p>Fresh 1.5B models train exclusively on the second configuration set. Each set then serves as its own control. "
            "Positive gaps mean using an unfamiliar menu is costly after averaging the two directions of transfer.</p>"
        )
        add(
            _forest(
                [(_name(m), contrast(m + "_crossover", menu="both")) for m in (_CF, _TERM)],
                "Mean regret on unfamiliar minus familiar configurations, averaged over both training menus.",
                "Policy",
            )
        )
    add("<h3>Measurement and hardware checks</h3>")
    add(
        _forest(
            [
                (name, contrast(split=sp, regime=reg))
                for reg in ("capacity", "latency")
                for sp in _SPLITS
                for name in [_SPLITS[sp] + (" · slot cap" if reg == "capacity" else " · latency only")]
            ],
            "Same label contrast on new configurations. The latency-only tasks remove the strict slot cap.",
            "Evaluation",
        )
    )
    checks = ["Repeat measurements score the same deployment choices on the primary devices."]
    if contrast(split="transfer") is not None:
        checks.append("Held-out devices contribute no training cases and may use a different backend.")
    checks.append("These checks reuse the same workload blocks.")
    add('<p class="small">' + " ".join(checks) + "</p></section>")

    add(_tag("wins", "05   /   Consequences"))
    add(
        "<h2>How much does the size of a win matter?</h2>"
        "<p>A small advantage in a common state can lose to a large advantage in a rare state. "
        "The win-probability arm chooses the more frequent winner. Expected utility also accounts for the sizes of gains and losses.</p>"
    )
    sig = signal[0]
    add(
        f"<p><b>{int(sig['win_disagreements']):,} of {int(sig['n']):,}</b> retained pairs have different winners under these two rules. "
        "Pair selection deliberately favors some disagreements, so this count describes the training sample only.</p>"
    )
    if sig["win_disagreements"] == 0:
        add(
            '<p class="notice">The two targets are identical. This run cannot separate probability from magnitude.</p>'
        )
    add(
        _forest(
            [
                (size + " · " + reg, contrast("counterfactual-win", size=size, regime=reg))
                for reg in ("capacity", "latency")
                for size in ("0.5B", "1.5B")
            ],
            "Expected utility minus win probability on primary devices with new configurations. Both rules use the exact state probabilities.",
            "Checkpoint and task",
        )
    )
    add("</section>")

    add(_tag("behavior", "Mechanism checks"))
    add(
        "<h2>Did the policy match actions to the right cases?</h2>"
        "<p>Imagine shuffling a policy’s six actions among cases on the same device and workload block. "
        "This preserves how often it asks, tests or deploys. A positive assignment gain measures how much better it did by choosing where to use each action.</p>"
    )
    add(
        '<div class="cards">'
        + card("Actual regret gap", _diff(diff), "Expected utility minus sampled outcome")
        + card("After shuffling", _diff(mix), "Gap from action frequencies alone")
        + card("Extra assignment gain", _diff(gain), "Shuffled gap minus actual gap")
        + "</div>"
    )
    add(
        _forest(
            [(s, contrast(size=s, metric="assignment_gain")) for s in ("0.5B", "1.5B")],
            "Assignment gain difference on the primary tasks. Positive values favor expected utility training.",
            "Qwen2.5",
        )
    )
    if all(r.get("ask_answer_gain") is not None for r in [treatment, terminal]):
        add(
            "<h3>How much did the answer itself help?</h3>"
            "<p>On cases where each policy asked, replace the truthful answer with the prior-only preview forecast. "
            "Keep the fee fixed and leave all other actions untouched. Positive gains favor learning the actual constraint.</p>"
        )
        add(
            _table(
                "Average benefit of a truthful answer, counting zero on cases where the policy did not ask.",
                ["Policy", "Ask rate", "Answer gain, points"],
                (
                    _tr(_name(r["method"]), _rate(r["ask"]), _pt(r["ask_answer_gain"]))
                    for r in (treatment, terminal)
                ),
            )
        )
    add("<details><summary>Check the answer contrast, latency and tie handling</summary>")
    add(
        _forest(
            [("Answer gain", contrast(metric="ask_answer_gain"))],
            "Answer gain difference in utility points. Positive values favor expected utility training.",
            "Diagnostic",
        )
    )
    add(
        _forest(
            [
                ("Primary regret", main),
                ("Average over ties", contrast(metric="expected_regret_avg_ties")),
                ("Sampled regret", contrast(metric="regret")),
                ("Violation rate", contrast(metric="violation")),
            ],
            "Expected utility minus sampled outcome. Regret is in points and violations in percentage points. Negative values favor expected utility training.",
            "Diagnostic",
        )
    )
    add("</details>")
    add(
        '<p class="small">The action-flip rate compares the same case before and after rotating the answer letters. '
        "A flip means the chosen action changed. Logit ties indicate equal top scores. "
        "Violations average over the two operator states. Expected and sampled columns show regret in points.</p>"
    )
    add(_rates(focus, "Primary devices · 1.5B and controls · New configurations with a slot cap · Default prices"))
    add("</section>")

    add(_tag("tables", "Replication and reference tables"))
    add("<h2>Can the original result be reproduced?</h2>")
    rep = [
        (
            _SPLITS[sp],
            contrast(
                "rep_counterfactual-rep_terminal",
                size="0.5B",
                regime="original",
                menu="seen",
                split=sp,
                metric="regret",
            ),
        )
        for sp in _SPLITS
    ]
    if any(r is not None for _, r in rep):
        add(
            _forest(
                rep,
                "Original task generator on fresh workloads, 0.5B. This comparison uses sampled regret.",
                "Evaluation",
            )
        )
    add(
        '<p class="small">The primary interval reflects variation across the workload blocks in this experiment. '
        "Other comparisons are diagnostic. Use the seed ranges and the paired tables when interpreting any apparent benefit. "
        "A dash marks a metric that does not apply or was unavailable.</p>"
    )
    add("<h3>All default-price results</h3>")
    for sp, platform in _SPLITS.items():
        for regime, condition in [
            ("capacity", "Slot cap"),
            ("latency", "Latency only"),
            ("original", "Original task"),
        ]:
            for menu in ("seen", "unseen"):
                for size in ("0.5B", "1.5B"):
                    rows = slice_for(sp, regime, menu, size)
                    if not any(r["size"] == size for r in rows):
                        continue
                    title = f"{platform} · {condition} · {menu.capitalize()} configurations · {size}"
                    add(f"<details><summary>{title}</summary>")
                    add(_regrets(rows, title + " · Decisions"))
                    add(_rates(rows, title + " · Sensitivity"))
                    add("</details>")
    add(
        '</section></main><footer class="wrap"><a href="#overall">Back to the primary comparison</a></footer></body></html>'
    )
    return "".join(html)
