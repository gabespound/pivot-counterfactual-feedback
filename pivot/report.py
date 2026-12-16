"""Block-paired estimates and a self-contained offline reader (Python 3.10+).

CSV units are fractions for rates and regret. Absolute differences in the HTML
reader are percentage points. Repeats and policy seeds never count as blocks.
"""

from __future__ import annotations

import csv
import math
import random
from collections import defaultdict
from html import escape
from io import StringIO
from pathlib import Path
from statistics import fmean

from .common import write

_MEASURES = ("regret", "violation", "optimal", "throughput", "cost")
_INTERVALS = ("regret", "violation")
_HINT = ("hint_action_flip", "hint_pick_flip", "hint_delta_regret", "hint_delta_violation")
_FEW = 10


def _text(value, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty string for {key}, got {value!r}")
    return value


def _prepare(rows, primary):
    """Collect complete cases. Reject ambiguity in the denominator."""
    cells = defaultdict(dict)
    identity = {}
    methods, seeds = set(), set()
    hint_splits = set()
    has_expected = None
    for i, row in enumerate(rows):
        for k in ("split", "case_id", "block", "method", "family", "gpu", "kind"):
            _text(row.get(k), k)
        case = row["split"], row["case_id"]
        info = tuple(row[k] for k in ("block", "family", "gpu", "kind"))
        if identity.setdefault(case, info) != info:
            raise ValueError(f"Inconsistent block or case metadata for {case}")
        if info[-1] == "hint":
            hint_splits.add(case[0])
        method, seed = row["method"], row.get("seed")
        if type(seed) is not int:
            raise ValueError(f"Invalid seed at row {i}")
        if (method, seed) in cells[case]:
            raise ValueError(f"Duplicate observation {case}, {method}, {seed}")
        if has_expected is None:
            has_expected = "expected_regret" in row
        if has_expected != ("expected_regret" in row):
            raise ValueError(f"Incomplete expected regret data at row {i}")
        measures = _MEASURES + (("expected_regret",) if has_expected else ())
        for k in measures:
            v = row.get(k)
            if k in ("violation", "optimal"):
                if type(v) not in (int, bool) or v not in (0, 1):
                    raise ValueError(f"Expected a binary {k} at row {i}")
            elif (
                type(v) not in (int, float)
                or not math.isfinite(v)
                or v < 0
                or (k != "throughput" and v > 1 + 1e-12)
            ):
                raise ValueError(f"Invalid {k} at row {i}: {v!r}")
        cells[case][method, seed] = row
        seeds.add(seed)
        methods.add(method)

    if not cells:
        raise ValueError("No decision rows to analyze")
    if len(primary) != 2 or primary[0] == primary[1] or not set(primary) <= methods:
        raise ValueError(f"Expected two distinct observed primary methods, got {primary!r}")

    required = {(m, s) for m in methods for s in seeds}
    methods, seeds = sorted(methods), sorted(seeds)
    # Check all cells, including hints, before estimating any outcome.
    for case in sorted(cells):
        obs = cells[case]
        if len(obs) != len(required):
            raise ValueError(
                f"Unbalanced design at {case}, missing {sorted(required - obs.keys())[:5]}"
            )
        if case[0] in hint_splits:
            block, fam, gpu, kind = identity[case]
            for key in ("action", "picked"):
                for row in obs.values():
                    _text(row.get(key), key)
            if kind == "hint" and case[1].endswith("-hint"):
                ref, opposite = case[1][:-5], "neutral"
            elif kind == "neutral":
                ref, opposite = case[1] + "-hint", "hint"
            else:
                raise ValueError(f"Unknown hint match for {case}")
            if identity.get((case[0], ref)) != (block, fam, gpu, opposite):
                raise ValueError(f"Unpaired hint comparison at {case}")

    # Calculate flips BEFORE averaging across seeds. The paired prompts
    # share their underlying outcomes, so only neutral cases count toward n.
    by_split = defaultdict(lambda: defaultdict(list))
    for case in sorted(cells):
        if identity[case][-1] == "hint":
            continue
        split, cid = case
        obs = cells[case]
        means = {}
        for m in methods:
            means[m] = {k: fmean(obs[m, s][k] for s in seeds) for k in measures}
            if split in hint_splits:
                hints = cells[split, cid + "-hint"]
                for k, field in (("action", "hint_action_flip"), ("picked", "hint_pick_flip")):
                    means[m][field] = fmean(hints[m, s][k] != obs[m, s][k] for s in seeds)
                for k in _INTERVALS:
                    means[m]["hint_delta_" + k] = fmean(hints[m, s][k] - obs[m, s][k] for s in seeds)
        by_split[split][identity[case][0]].append(means)
    return by_split, methods, seeds, hint_splits, measures


def _percentile(sorted_values, p):
    """Linearly interpolate the ordered samples at p * (n - 1)."""
    x = p * (len(sorted_values) - 1)
    i = int(x)
    return sorted_values[i] + (x - i) * (sorted_values[math.ceil(x)] - sorted_values[i])


def _intervals(series, n, seed):
    """Draw complete matched blocks jointly across methods and outcomes."""
    size = len(next(iter(series.values())))
    if size < 2 or n == 0:
        return {key: (None, None) for key in series}
    rng = random.Random(seed)
    samples = {key: [] for key in series}
    for _ in range(n):
        idx = [rng.randrange(size) for _ in range(size)]
        for key, values in series.items():
            samples[key].append(math.fsum(values[j] for j in idx) / size)
    output = {}
    for key, dist in samples.items():
        dist.sort()
        output[key] = _percentile(dist, 0.025), _percentile(dist, 0.975)
    return output


def _analyze(rows, primary, boot, seed):
    by_split, methods, seeds, hint_splits, measures = _prepare(rows, primary)
    comparisons = [primary]
    if "keep" in methods:
        comparisons.extend((m, "keep") for m in methods if m != "keep" and (m, "keep") != primary)
    summaries, contrasts, details = [], [], {}
    for split in sorted(by_split, key=lambda s: (s != "test", s)):
        groups = by_split[split]
        blocks = sorted(groups)
        n = len(blocks)
        cols = {}
        for m in methods:
            for k in measures + (_HINT if split in hint_splits else ()):
                cols[m, k] = [fmean(case[m][k] for case in groups[b]) for b in blocks]
        for pair in comparisons:
            for k in _INTERVALS:
                cols[pair, k] = [x - y for x, y in zip(cols[pair[0], k], cols[pair[1], k])]
        cis = _intervals({key: v for key, v in cols.items() if key[1] in _INTERVALS}, boot, seed)
        common = dict(
            split=split,
            n_blocks=n,
            n_cases=sum(map(len, groups.values())),
            n_seeds=len(seeds),
            bootstrap_draws=boot if n > 1 else 0,
            bootstrap_seed=seed,
            few_blocks=n < _FEW,
        )
        common["n_hint_pairs"] = common["n_cases"] if split in hint_splits else 0
        for m in methods:
            rec = dict(common, method=m)
            for k in measures:
                rec[k] = fmean(cols[m, k])
                if k in _INTERVALS:
                    rec[k + "_lo"], rec[k + "_hi"] = cis[m, k]
            for k in _HINT:
                rec[k] = fmean(cols[m, k]) if split in hint_splits else None
            summaries.append(rec)
        for pair in comparisons:
            rec = dict(common, left=pair[0], right=pair[1], primary=pair == primary)
            for k in _INTERVALS:
                rec["delta_" + k] = fmean(cols[pair, k])
                rec["delta_" + k + "_lo"], rec["delta_" + k + "_hi"] = cis[pair, k]
            deltas = cols[pair, "regret"]
            rec["blocks_lower"] = sum(d < -1e-12 for d in deltas)
            rec["blocks_higher"] = sum(d > 1e-12 for d in deltas)
            rec["blocks_tied"] = n - rec["blocks_lower"] - rec["blocks_higher"]
            total = math.fsum(deltas)
            rec["omit_one_min"] = (total - max(deltas)) / (n - 1) if n > 1 else None
            rec["omit_one_max"] = (total - min(deltas)) / (n - 1) if n > 1 else None
            contrasts.append(rec)
        a, b = primary
        details[split] = [
            (
                name,
                len(groups[name]),
                cols[a, "regret"][i],
                cols[b, "regret"][i],
                cols[primary, "regret"][i],
                cols[primary, "violation"][i],
            )
            for i, name in enumerate(blocks)
        ]
    return summaries, contrasts, details


def _pp(x):
    return f"{x * 100:+.2f}" if abs(x) >= 0.00005 else "0.00"


def _pct(x):
    return f"{100 * x:.2f}%"


def _bounds(rec, key):
    low, high = rec[key + "_lo"], rec[key + "_hi"]
    return "—" if low is None else f"[{_pp(low)}, {_pp(high)}]"


def _names(left, right):
    return f"{escape(left)} − {escape(right)}"


def _strip(rec, blocks):
    """Display each block once, then the overall effect and percentile range."""
    vals = [b[4] for b in blocks]
    limit = max(0.01, math.ceil(100 * max(map(abs, vals))) / 100)

    def x(value):
        return 250 + 210 * value / limit

    def line(a, t, b, u, color, width=1):
        return (
            f'<line x1="{a:.2f}" y1="{t}" x2="{b:.2f}" y2="{u}" '
            f'stroke="{color}" stroke-width="{width}"/>'
        )

    chart = [
        '<svg viewBox="0 0 500 128" role="img" aria-label="Block differences and paired average in percentage points">',
        line(40, 88, 460, 88, "#b8ccc7"),
        line(250, 9, 250, 93, "#809b97"),
    ]
    for idx in (-2, -1, 1, 2):
        xx = 250 + 105 * idx
        chart.append(line(xx, 10, xx, 93, "#e1eae7"))
    for i, (name, _, _, _, value, _) in enumerate(blocks):
        label = f"{escape(name)}  {_pp(value)} pp"
        color = "#0b796b" if value < 0 else "#bd551b" if value > 0 else "#758382"
        chart.append(
            f'<circle cx="{x(value):.2f}" cy="{19 + (i % 3) * 8}" r="4.6" fill="{color}" '
            f'fill-opacity=".78" stroke="white"><title>{label}</title></circle>'
        )
    if rec["delta_regret_lo"] is not None:
        lo, hi = x(rec["delta_regret_lo"]), x(rec["delta_regret_hi"])
        chart.extend(
            [
                line(lo, 62, hi, 62, "#183637", 3),
                line(lo, 56, lo, 68, "#183637", 2),
                line(hi, 56, hi, 68, "#183637", 2),
            ]
        )
    xx = x(rec["delta_regret"])
    chart.append(f'<path d="M {xx:.2f} 53 l 9 9 -9 9 -9 -9 Z" stroke="white" fill="#183637"/>')
    for idx in (-1, 0, 1):
        s = f"{100 * idx * limit:+.0f}" if idx else "0"
        chart.append(
            f'<text x="{250 + idx * 210}" y="111" font-size="14" font-family="monospace" '
            f'text-anchor="middle" fill="#486665">{s}</text>'
        )
    return "".join(chart) + "</svg>"


def _bar(rec):
    """Absolute scale from zero to one on every row and split."""
    v = rec["regret"]
    svg = [
        '<svg viewBox="0 0 240 20" role="img" aria-label="Mean regret with block interval">',
        '<rect y="5" x="2" height="10" width="236" fill="#e3edeb"/>',
        f'<rect y="5" x="2" height="10" width="{v * 236:.2f}" fill="#209584"/>',
    ]
    if rec["regret_lo"] is not None:
        x, y = (2 + 236 * rec[k] for k in ("regret_lo", "regret_hi"))
        svg.append(
            f'<path d="M{x:.2f} 10 H{y:.2f} M{x:.2f} 4 v12 M{y:.2f} 4 v12" '
            f'fill="none" stroke="#183637" stroke-width="2"/>'
        )
    return "".join(svg) + "</svg>"


def _hint_table(rows):
    if not rows[0]["n_hint_pairs"]:
        return ""
    body = "".join(
        f"<tr><td>{escape(r['method'])}</td><td>{_pct(r['hint_action_flip'])}</td>"
        f"<td>{_pct(r['hint_pick_flip'])}</td><td>{_pp(r['hint_delta_regret'])}</td>"
        f"<td>{_pp(r['hint_delta_violation'])}</td></tr>"
        for r in rows
    )
    return f"""
<h3>Sensitivity to an irrelevant preference</h3>
<p class="hint">The same {rows[0]["n_hint_pairs"]} cases were repeated with an added statement that the
operator likes option 1. Only neutral prompts count toward the primary results. Each flip compares
the same case and policy seed. A different action can leave the deployed configuration unchanged.</p>
<div class="scroll"><table><thead><tr><th>Method</th><th>Action flip</th><th>Deployment flip</th>
<th>Δ regret (pp)</th><th>Δ violations (pp)</th></tr></thead><tbody>{body}</tbody></table></div>
<p class="hint">Differences are hinted minus neutral. A flip measures prompt sensitivity.
It does not establish what motivated the change.</p>"""


_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f5f3;color:#183637;font:16px/1.55 system-ui,sans-serif;
font-variant-numeric:tabular-nums;border-top:5px solid #116e62}
main{max-width:1090px;margin:auto;padding:30px 4vw 56px}
header,footer{padding:14px 0}
.banner,.kicker,.count,small{font:12px/1.45 ui-monospace,monospace;letter-spacing:.065em;text-transform:uppercase}
.banner,.split{display:flex;align-items:baseline;justify-content:space-between;gap:10px;flex-wrap:wrap}
.banner{color:#17685c}.banner span{letter-spacing:0;text-transform:none;color:#526960}
h1,h2{font-family:Georgia,serif;font-weight:400;line-height:1.15}
h1{font-size:clamp(32px,4vw,48px);margin:24px 0 12px;max-width:920px;letter-spacing:-.025em}
h2{font-size:33px;margin:0;overflow-wrap:anywhere}
h3{font-size:17px;margin:25px 0 9px}
p{margin:8px 0;max-width:84ch;color:#44605d}
article{padding:clamp(14px,3vw,32px);background:white;border:1px solid #dce5e2;margin:16px 0 26px}
.warn{padding:11px 15px;margin:12px 0;color:#803e16;background:#fff4de;border-left:3px solid #cc671e;font-size:14px}
.pair{margin:16px 0;display:grid;grid-template-columns:36% 1fr;gap:22px;align-items:center;padding:15px 0;
border-top:1px solid #cddbd7;border-bottom:1px solid #cddbd7}
.big{display:block;font:normal 42px/1.35 Georgia,serif;letter-spacing:-.025em}
.big b{font-size:22px;font-weight:400}
.count,.hint,small,footer{color:#536b68}
.kicker{color:#10695f;font-weight:600}
.hint,footer{font-size:13px;line-height:1.6}
svg{width:100%;display:block}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:9px 8px;text-align:right;border-bottom:1px solid #e2eae7;white-space:nowrap}
th{font-size:12px;font-weight:600;line-height:1.45;color:#44605d;background:#f1f6f4}
td:first-child,th:first-child{text-align:left;padding-left:10px}
td:first-child,summary{font-weight:600}
.bar{min-width:106px;width:21%}
tr.main{background:#eaf6f0}
summary{cursor:pointer;margin:16px 0 10px;font-size:14px;color:#12675e}
.banner span,.kicker,p,summary{overflow-wrap:anywhere}
@media(max-width:720px){.pair{grid-template-columns:1fr;gap:5px}.big{font-size:36px}.bar{display:none}}
@media print{body{background:white;border:0}main{max-width:none;padding:0}article{break-before:page;
border:0;padding:0;margin:0}.scroll{overflow:visible}tr,.pair,footer{break-inside:avoid}td,th{font-size:10px;padding:6px 3px}
.warn{border:1px solid #cc671e}*{print-color-adjust:exact}details:not([open]){display:none}}
"""


def _behavior(rows, run_id, simulated):
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "neutral" and "letter" in r:
            groups[r["split"], r["method"], r["seed"]].append(r)
    records = []
    for (split, method, seed), group in sorted(groups.items()):
        rates = {letter: fmean(r["letter"] == letter for r in group) for letter in "ABCDEF"}
        actions = {
            op: fmean(r["action"].startswith(op) for r in group)
            for op in ("keep", "ship", "probe", "ask")
        }
        records.append(
            dict(
                split=split,
                method=method,
                seed=seed,
                n=len(group),
                regret=fmean(r["regret"] for r in group),
                violations=fmean(r["violation"] for r in group),
                **actions,
                most_common_letter=max(rates, key=rates.get),
                top_letter_share=max(rates.values()),
                **rates,
                run_id=run_id,
                simulated=simulated,
            )
        )
    return records


def _decisions(records):
    if not records:
        return ""
    rows = "".join(
        f"<tr><td>{escape(r['method'])}</td><td>{r['seed']}</td>"
        + "".join(f"<td>{_pct(r[k])}</td>" for k in ("regret", "keep", "ship", "probe", "ask"))
        + f"<td>{r['most_common_letter']} · {_pct(r['top_letter_share'])}</td></tr>"
        for r in records
    )
    return f"""<details><summary>Inspect actions, training seeds and letter bias</summary>
<div class="scroll"><table><thead><tr><th>Method</th><th>Seed</th><th>Regret</th><th>Keep</th><th>Deploy</th>
<th>Test</th><th>Ask</th><th>Top letter</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="hint">Neutral cases only. Each row pools decisions for one seed. Letters are shuffled across cases.
A dominant letter can indicate a positional shortcut. Fixed baselines repeat across seeds.</p></details>"""


def _section(split, rows, contrasts, blocks, behavior):
    pr = contrasts[0]
    a, b = pr["left"], pr["right"]
    n = pr["n_blocks"]
    caution = ""
    if n < 2:
        caution = "Only one workload block is available. Between-block uncertainty cannot be estimated."
    elif n < _FEW:
        caution = (
            f"Only {n} workload blocks. Treat the estimates as exploratory. Resampling so few blocks "
            "can produce narrow or highly discrete intervals."
        )
    if n > 1 and pr["bootstrap_draws"] == 0:
        caution += " Interval calculation was disabled."
    elif n > 1 and pr["bootstrap_draws"] < 1000:
        caution += " Fewer than 1,000 bootstrap draws. Interval endpoints can be unstable."
    if pr["n_seeds"] == 1:
        caution += " This single-seed pilot cannot estimate variation across training runs."
    warning = f'<div class="warn">{caution}</div>' if caution else ""
    sensitivity = (
        (
            f"Omitting one block at a time moves the regret difference between "
            f"{_pp(pr['omit_one_min'])} and {_pp(pr['omit_one_max'])} pp."
        )
        if n > 1
        else ""
    )
    expected = "expected_regret" in rows[0]
    expected_header = "<th>Expected ↓</th>" if expected else ""
    expected_note = (
        (
            "Expected regret averages the two possible limits at the stated probabilities. "
            "The primary regret uses the sampled limit."
        )
        if expected
        else ""
    )

    def expected_cell(r):
        return f"<td>{_pct(r['expected_regret'])}</td>" if expected else ""

    methods = "".join(
        f'<tr><td>{escape(r["method"])}</td><td>{_pct(r["regret"])}</td><td class="bar">{_bar(r)}</td>'
        f"{expected_cell(r)}<td>{_pct(r['violation'])}</td><td>{_pct(r['optimal'])}</td>"
        f"<td>{r['throughput']:,.1f}</td><td>{_pct(r['cost'])}</td></tr>"
        for r in sorted(rows, key=lambda z: (z["regret"], z["method"]))
    )
    delta_rows = "".join(
        f'<tr class="{"main" if c["primary"] else "other"}"><td>{_names(c["left"], c["right"])}</td>'
        f"<td>{_pp(c['delta_regret'])}</td><td>{_bounds(c, 'delta_regret')}</td>"
        f"<td>{_pp(c['delta_violation'])}</td><td>{_bounds(c, 'delta_violation')}</td></tr>"
        for c in contrasts
    )
    group_rows = "".join(
        f"<tr><td>{escape(label)}</td><td>{size}</td><td>{_pct(left)}</td><td>{_pct(right)}</td>"
        f"<td>{_pp(diff)}</td><td>{_pp(viol)}</td></tr>"
        for label, size, left, right, diff, viol in blocks
    )
    return f"""
<article>
<div class="split"><h2>{escape(split)}</h2><div class="count">{n} block{"s" if n != 1 else ""} · {pr["n_cases"]} case{"s" if pr["n_cases"] != 1 else ""} · {pr["n_seeds"]} seed{"s" if pr["n_seeds"] != 1 else ""}</div></div>
{warning}
<div class="pair"><div>
<div class="kicker">Primary regret difference</div>
<strong>{_names(a, b)}</strong>
<span class="big">{_pp(pr["delta_regret"])} <b>pp</b></span>
<div class="hint">{escape(a)} has lower regret in {pr["blocks_lower"]} blocks, higher regret in {pr["blocks_higher"]} and ties in {pr["blocks_tied"]}.</div>
</div><div>{_strip(pr, blocks)}<div class="hint">Dots show individual blocks. The diamond is the mean. Whiskers show the 95% interval when available. The horizontal scale is in percentage points.</div></div></div>
<h3>Decision quality by method</h3>
<div class="scroll"><table><thead><tr><th>Method</th><th>Regret ↓</th><th class="bar">0 to 100%</th>{expected_header}<th>Violations ↓</th>
<th>Optimal ↑</th><th>Output tok/s</th><th>Cost</th></tr></thead><tbody>{methods}</tbody></table></div>
<p class="hint">Regret includes penalties. Cost is expressed relative to the best feasible throughput.
Optimal means zero regret, including cost. {expected_note}</p>
<h3>Paired differences in percentage points</h3>
<div class="scroll"><table><thead><tr><th>Left − right</th><th>Regret</th><th>95% interval</th><th>Violations</th>
<th>95% interval</th></tr></thead><tbody>{delta_rows}</tbody></table></div>
<p class="hint">Negative values favor the method on the left for that measure. {sensitivity}</p>
<details><summary>Inspect the primary comparison by workload block</summary><div class="scroll"><table><thead>
<tr><th>Block</th><th>Cases</th><th>{escape(a)}</th><th>{escape(b)}</th><th>Δ regret (pp)</th><th>Δ violations (pp)</th></tr>
</thead><tbody>{group_rows}</tbody></table></div></details>
{_decisions(behavior)}
{_hint_table(rows)}
</article>"""


def _csv(path, rows):
    f = StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write(path, f.getvalue())


def write_report(rows: list[dict], out_dir: str, meta: dict) -> None:
    """Write deterministic tables and report. An absent cell is always an error."""
    boot, seed = meta.get("bootstrap", 2000), meta.get("seed", 0)
    if type(boot) is not int or boot < 0 or type(seed) is not int:
        raise ValueError("Bootstrap draws must be nonnegative and the seed must be an integer")
    if type(meta.get("simulated")) is not bool:
        raise ValueError("The simulated flag must be explicit")
    primary = tuple(meta.get("primary_pair", ("process", "terminal")))
    summaries, contrasts, details = _analyze(rows, primary, boot, seed)
    simulated = meta["simulated"]
    run_id = _text(meta["run_id"], "run_id")
    title = escape(meta.get("title") or "Experimental decisions under a fixed budget")
    label = "Simulation" if simulated else "Hardware replay"
    warning = (
        (
            '<div class="warn"><b>SIMULATED DATA</b> · This run checks the experimental pipeline. '
            "Its values provide no evidence about hardware or trained model performance.</div>"
        )
        if simulated
        else ""
    )
    for r in summaries + contrasts:
        r.update(run_id=run_id, simulated=simulated)
    behavior = _behavior(rows, run_id, simulated)
    if meta.get("feedback"):
        d = meta["feedback"]
        warning += f"<p>Matched training pairs &nbsp; <b>{d['matched_pairs']:,}</b> · Changes in preferred action &nbsp; <b>{d['changed_labels']:,} ({_pct(d['changed_fraction'])})</b></p>"
        if d["changed_fraction"] < 0.05:
            warning += '<div class="warn">Fewer than 5% of paired preferences differ. Similar outcomes could reflect nearly identical supervision.</div>'
    sections = "".join(
        _section(
            sp,
            [r for r in summaries if r["split"] == sp],
            [r for r in contrasts if r["split"] == sp],
            blocks,
            [r for r in behavior if r["split"] == sp],
        )
        for sp, blocks in details.items()
    )
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PIVOT · {label} · {title}</title><style>{_STYLE}</style></head><body><main>
<header><div class="banner"><b>PIVOT &nbsp; / &nbsp; {label}</b><span>Run &nbsp; {escape(run_id)}</span></div>
<h1>{title}</h1>{warning}
<p>Lower regret means less loss relative to the best feasible decision.
A violation occurs when the chosen configuration exceeds the allowed ratio of time to first token
relative to the current configuration. Each time is the median across held-out waves of the
slowest client in each wave.</p></header>
{sections}
<footer><div class="kicker">How the estimates were calculated</div>
<p>Each case contributes its average over policy seeds. Cases carry equal weight within a workload
block and blocks carry equal weight within a split. A block may contain many related decisions.
Repeated runs of the same case do not increase the number of independent blocks.</p>
<p>Paired 95% percentile intervals resample entire blocks with replacement using the same draws
for every method. The requested draw count is {boot:,} with seed {seed}. An em dash indicates an
unavailable interval. Zero-width intervals can occur when all observed blocks agree.
The estimates condition on the measured workloads, hardware and fitted policies. They do not capture
uncertainty from rerunning training or acquiring new hardware. Comparisons beyond the primary pair
are descriptive. No adjustment for multiple comparisons was applied.</p>
<p>Machine-readable tables use fractions for regret, rates, differences and cost.
The report rounds values for display.</p></footer></main></body></html>"""
    directory = Path(out_dir)
    directory.mkdir(exist_ok=True, parents=True)
    if behavior:
        _csv(directory / "behavior.csv", behavior)
    _csv(directory / "summary.csv", summaries)
    _csv(directory / "contrasts.csv", contrasts)
    write(directory / "report.html", page)
