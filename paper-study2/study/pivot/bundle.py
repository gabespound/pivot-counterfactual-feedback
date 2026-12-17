"""A self-contained read-only replay kit. No checkpoints, SSH addresses, user paths or local logs."""

from pathlib import Path
import hashlib
import re
from zipfile import ZipFile, ZIP_DEFLATED
from .common import ROOT, sourcehash, filehash, read, rows, digest
from .tasks import config
from .workflow import Work, schedule
from . import scale, layout

OUTPUTS = [
    "cases.jsonl",
    "replication.jsonl",
    "training_pairs.jsonl",
    "reverse_cases.jsonl",
    "reverse_labels.jsonl",
    "crossover.csv",
    "price_response.csv",
    "flips.csv",
    "design.json",
    "measurement_quality.json",
    "summary.csv",
    "contrasts.csv",
    "costs.csv",
    "by_block_seed.csv",
    "cost_blocks.csv",
    "conflict_pairs.csv",
    "actions.csv",
    "information.csv",
    "report.html",
]


def code():
    for name in ("README.md", "LICENSE", "run.py", "run.sh"):
        yield ROOT / name
    for pattern in ("pivot/*.py", "tests/*.py", "configs/*.json", "tools/*.py", "docs/*.md"):
        yield from sorted(ROOT.glob(pattern))


def plan():
    return digest(
        {f.relative_to(ROOT).as_posix(): filehash(f) for f in code() if f.name != "README.md"}
    )


def seal(rd, name):
    f = rd / name
    return {name: filehash(f)}


def checked(rd, name):
    f = rd / name
    if read(rd / (name + ".digest")) != seal(rd, name):
        raise ValueError("altered measurement cache " + name)
    return rows(f)


def manifest(rd, c, sim, hardware, policies):
    return dict(
        run=rd.name,
        source=sourcehash(),
        plan=plan(),
        config=digest(c),
        simulated=sim,
        machines=hardware,
        policies=policies,
        primary="test/capacity/unseen/1.5B/counterfactual-terminal/expected_regret",
    )


def replay(rd):
    m = read(rd / "manifest.json")
    sim = m["simulated"]
    if type(sim) != bool or sim != (rd.name == "demo"):
        raise ValueError("invalid run identity")
    c = config(sim)
    saved = read(rd / "config.json")
    c["devices"] = layout.validate(saved) if sim else layout.from_machines(m["machines"])
    if saved != c or m != manifest(rd, c, sim, m["machines"], m["policies"]):
        raise ValueError("source or study plan changed")
    if not sim:
        from .fleet import _verify

        _verify(m["machines"])
        if m["policies"]["policies"] != {s: scale.policy_id(s) for s in c["sizes"]}:
            raise ValueError("wrong policy")

    def compare(name, s):
        if name not in OUTPUTS or filehash(rd / name) != hashlib.sha256(s.encode()).hexdigest():
            raise ValueError("Recomputation mismatch: " + name)

    w = Work(rd, c, checked(rd, "waves.jsonl"), sim)
    w.metadata(compare)
    return w.analyze(checked(rd, "confirm.jsonl"), compare)


def files(rd):
    yield from code()
    for name in [
        "config.json",
        "manifest.json",
        "waves.jsonl",
        "confirm.jsonl",
        "waves.jsonl.digest",
        "confirm.jsonl.digest",
        *OUTPUTS,
    ]:
        yield rd / name
    if rd.name != "demo":
        yield rd / "preflight.json"
        for sz, arm, k in schedule(read(rd / "config.json")):
            for f in scale.FILES:
                yield rd / "fits" / sz / arm / str(k) / f


def verify(path):
    with ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate file")
        checks = {}
        for line in z.read("SHA256SUMS").decode("utf8").splitlines():
            match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_./-]+)", line)
            if (
                not match
                or match[2] in checks
                or ".." in Path(match[2]).parts
                or Path(match[2]).is_absolute()
            ):
                raise ValueError("bad inventory")
            checks[match[2]] = match[1]
        if set(names) != set(checks) | {"SHA256SUMS"} or "run.py" not in checks:
            raise ValueError("file list mismatch")
        for f, sha in checks.items():
            with z.open(f) as fp:
                h = hashlib.sha256()
                for buf in iter(lambda: fp.read(1024 * 1024), b""):
                    h.update(buf)
                if h.hexdigest() != sha:
                    raise ValueError("hash mismatch " + f)
    return len(checks)


def pack(rd):
    folder = ROOT / "return"
    folder.mkdir(exist_ok=True)
    dst = folder / ("PIVOT2-" + rd.name + "-results.zip")
    temp = dst.with_suffix(".partial")
    with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=5) as archive:
        entries = {}
        for p in files(rd):
            if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(ROOT):
                raise ValueError(f"not a file {p}")
            k = str(p.relative_to(ROOT))
            if k in entries:
                raise ValueError(k)
            entries[k] = filehash(p)
            archive.write(p, k)
        archive.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(entries.items())))
    verify(temp)
    temp.replace(dst)
    return dst
