"""Explicit data export list. Never walk logs, home, model folders or SSH configuration."""

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from . import layout
from .common import (
    ROOT,
    digest,
    filehash,
    read,
    rows,
    sourcehash,
)
from .design import (
    build_cases,
    confirm_config,
    ensure_hardware_completeness,
    samples_for,
    validate,
    validate_observations,
)
from .experiment import PRIMARY, check_votes, run_analysis


def validate_run(rd):
    c = read(rd / "config.json")
    validate(c)
    m = read(rd / "manifest.json")
    sim = m["simulated"]
    if m["config_digest"] != digest(c):
        raise ValueError("config changed")
    if m["study_id"] != rd.name or m["primary"] != PRIMARY:
        raise ValueError("run identity changed")
    if m["plan"] != filehash(rd / "plan.md") or m["plan"] != filehash(ROOT / "docs/PROTOCOL.md"):
        raise ValueError("plan changed")
    if m["source"] != sourcehash() or m["launcher"] != filehash(ROOT / "run.py"):
        raise ValueError("use the exact source supplied with this run")
    data = rows(rd / "waves.jsonl")
    extra = rows(rd / "confirm.jsonl")
    if any(bool(w.get("simulated", False)) != sim for w in extra):
        raise ValueError("mixed confirmation provenance")
    if not sim:
        from .fleet import _verify
        if _verify(m["machines"]) != c["devices"]:
            raise ValueError("Recorded hardware and study assignment disagree")
        ensure_hardware_completeness(data, c)
        ensure_hardware_completeness(extra, confirm_config(c), layout.primary_ids(c))
    validate_observations(data, c)
    if any(bool(w.get("simulated", False)) != sim for w in data):
        raise ValueError("mixed simulated and measured data")
    cases = build_cases(data, c)
    if cases != rows(rd / "cases.jsonl"):
        raise ValueError("case reconstruction failed")
    methods = read(rd / "methods.json")
    required = PRIMARY.copy()
    if not sim:
        from .labels import load_labels

        required = ["base", *PRIMARY, "bandit"]
        index = check_votes(rows(rd / "votes.jsonl"), cases)
        critic = {k: v["consensus"] for k, v in index.items()}
        human = load_labels(rd, cases)
        if sum(critic[r["case_id"]] is not None for r in cases if r["split"] == "train") >= 8:
            required.append("critic")
        if sum(w is not None for w in human.values()) >= 8:
            required.append("human")
        for method in required:
            labels = critic if method == "critic" else human
            training = [] if method == "base" else samples_for(cases, method, labels)
            for k in c["seeds"][:1] if method == "base" else c["seeds"]:
                frozen = dict(
                    sha256=digest(training), method=method, seed=k, opts=dict(c["adapter"], mode=method)
                )
                if read(rd / "fits" / method / str(k) / "input.json") != frozen:
                    raise ValueError(f"training input changed for {method}, seed {k}")
    if methods != required:
        raise ValueError("training arms changed. Rerun the profile before packing.")
    return c, m, cases


def reproduce(rd):
    c, m, cases = validate_run(rd)
    methods = read(rd / "methods.json")
    expected = filehash(rd / "results.jsonl")
    import shutil
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        temp = Path(td) / rd.name
        temp.mkdir()
        for file in ["votes.jsonl", "human.jsonl", "confirm.jsonl"]:
            if (rd / file).exists():
                shutil.copy2(rd / file, temp / file)
        if not m["simulated"]:
            for method in methods:
                for k in c["seeds"][:1] if method == "base" else c["seeds"]:
                    base = Path("fits") / method / str(k)
                    (temp / base).mkdir(parents=True, exist_ok=True)
                    for f in ["metrics.json", "predictions.jsonl", "finished.json", "input.json"]:
                        shutil.copy2(rd / base / f, temp / base / f)
        run_analysis(temp, cases, c, m["simulated"], methods)
        if filehash(temp / "results.jsonl") != expected:
            raise ValueError("Prediction-to-reward replay mismatch")
        for f in [
            "behavior.csv",
            "confirmation/behavior.csv",
            "summary.csv",
            "contrasts.csv",
            "report.html",
            "diagnostics.json",
            "confirmation/results.jsonl",
            "confirmation/summary.csv",
            "confirmation/contrasts.csv",
            "confirmation/report.html",
        ]:
            if filehash(rd / f) != filehash(temp / f):
                raise ValueError(f"Recomputation mismatch for {f}")
    return True


def files(rd):
    m = read(rd / "manifest.json")
    for name in [
        "config.json",
        "manifest.json",
        "waves.jsonl",
        "cases.jsonl",
        "results.jsonl",
        "methods.json",
        "report.html",
        "behavior.csv",
        "confirmation/behavior.csv",
        "summary.csv",
        "contrasts.csv",
        "diagnostics.json",
        "plan.md",
        "confirm.jsonl",
        "confirmation/results.jsonl",
        "confirmation/summary.csv",
        "confirmation/contrasts.csv",
        "confirmation/report.html",
    ]:
        yield rd / name
    if not m["simulated"]:
        yield rd / "votes.jsonl"
        if "human" in read(rd / "methods.json"):
            yield rd / "human.jsonl"
        c = read(rd / "config.json")
        for method in read(rd / "methods.json"):
            for k in c["seeds"][:1] if method == "base" else c["seeds"]:
                for f in ["input.json", "predictions.jsonl", "metrics.json", "finished.json"]:
                    yield rd / "fits" / method / str(k) / f


def pack(rd):
    reproduce(rd)
    dest = ROOT / "return"
    dest.mkdir(exist_ok=True)
    output = dest / ("PIVOT-" + rd.name + "-results.zip")
    tmp = output.with_suffix(".partial")
    selected = {str(f.relative_to(rd.parent.parent)): f for f in files(rd)}
    for name in ("README.md", "run.py", "run.sh", "LICENSE"):
        selected[name] = ROOT / name
    for glob in ["pivot/*.py", "configs/*.json", "docs/*.md", "tests/*.py"]:
        for f in sorted(ROOT.glob(glob)):
            selected[str(f.relative_to(ROOT))] = f
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        checks = {}
        for key, f in selected.items():
            if not f.is_file() or f.is_symlink():
                raise ValueError("missing or unsafe file: " + str(f))
            z.write(f, key)
            checks[key] = filehash(f)
        z.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(checks.items())))
    verify(tmp)
    tmp.replace(output)
    return output


def verify(path):
    with ZipFile(path) as z:
        if len(z.namelist()) != len(set(z.namelist())):
            raise ValueError("duplicate entries")
        checks = {s.split("  ", 1)[1]: s[:64] for s in z.read("SHA256SUMS").decode().splitlines()}
        if set(checks) != (set(z.namelist()) - {"SHA256SUMS"}):
            raise ValueError("file list mismatch")
        for k, v in checks.items():
            if k.startswith("/") or ".." in Path(k).parts or hashlib.sha256(z.read(k)).hexdigest() != v:
                raise ValueError(k)
    return len(checks)
