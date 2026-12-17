#!/usr/bin/env python3
"""PIVOT paired deployment decision study. See README.md for the runbook."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from pivot import bundle, fleet, layout, hardware, policy_setup
from pivot.common import (
    ROOT,
    canon,
    digest,
    filehash,
    freeze,
    lock,
    log,
    read,
    rows,
    sourcehash,
    write,
    write_rows,
)
from pivot.design import (
    build_cases,
    confirm_config,
    ensure_hardware_completeness,
    public,
    synthetic,
    validate,
)
from pivot.experiment import (
    PRIMARY,
    check_votes,
    run_analysis,
    train_arms,
    training_log,
)


def run(profile, tag, remote=None, machines=None, policy=None, devices=None):
    sim = profile == "demo"
    rd = ROOT / "runs" / (profile + tag)
    rd.mkdir(exist_ok=True, parents=True)
    c = read("configs/" + ("pilot" if sim else profile) + ".json")
    c["devices"] = (devices or layout.synthetic_devices()) if sim else layout.from_machines(machines)
    validate(c)
    manifest = dict(
        simulated=sim,
        study_id=rd.name,
        source=sourcehash(),
        config_digest=digest(c),
        launcher=filehash(ROOT / "run.py"),
        plan=filehash("docs/PROTOCOL.md"),
        machines=machines or {},
        policy=policy or {},
        primary=PRIMARY,
        fixture="frequency only, no model" if sim else None,
    )
    freeze(rd / "config.json", c)
    freeze(rd / "manifest.json", manifest)
    write(rd / "plan.md", Path("docs/PROTOCOL.md").read_text())
    if not (rd / "waves.jsonl").exists():
        if sim:
            data = synthetic(c)
        else:
            data = fleet.measure(remote, machines, rd)
        write_rows(
            rd / "waves.jsonl",
            sorted(data, key=lambda x: (x["gpu"], x["config"], x["workload"], x["rep"])),
        )
    data = rows(rd / "waves.jsonl")
    if not sim:
        ensure_hardware_completeness(data, c)
    cases = build_cases(data, c)
    if (rd / "cases.jsonl").exists() and cases != rows(rd / "cases.jsonl"):
        raise RuntimeError("changed measurements")
    write_rows(rd / "cases.jsonl", cases)
    write_rows(rd / "public.jsonl", map(public, cases))
    diagnostics = training_log(cases)
    log(
        profile, "waves", len(data), "cases", len(cases), "pre-training diagnostics", canon(diagnostics)
    )
    if not diagnostics["matched_pairs"]:
        raise RuntimeError("No usable paired feedback. Check the measurement design.")
    methods = PRIMARY.copy()
    if sim:
        write_rows(rd / "confirm.jsonl", synthetic(confirm_config(c)))
    else:
        # Run phases sequentially. In a single-device run they share the same accelerator.
        methods = ["base", *PRIMARY, "bandit"]
        if not (rd / "votes.jsonl").exists():
            votes = fleet.measure(remote, machines, rd, "votes")
            check_votes(votes, cases)
            write_rows(rd / "votes.jsonl", votes)
        if not (rd / "confirm.jsonl").exists():
            write_rows(rd / "confirm.jsonl", fleet.measure(remote, machines, rd, "confirm"))
        train_arms(rd, c, methods)
        index = check_votes(rows(rd / "votes.jsonl"), cases)
        accepted = sum(
            index[r["case_id"]]["consensus"] is not None for r in cases if r["split"] == "train"
        )
        if accepted >= 8:
            train_arms(rd, c, ["critic"])
            methods.append("critic")
        else:
            log("Critic DPO omitted. Fewer than eight order-stable pairs:", accepted)
        with lock(rd / ".human.lock"):
            if (rd / "human.jsonl").exists():
                from pivot.labels import load_labels

                labels = load_labels(rd, cases)
                if sum(v is not None for v in labels.values()) >= 8:
                    freeze(rd / "fits/human/labels.json", dict(sha256=filehash(rd / "human.jsonl")))
                    train_arms(rd, c, ["human"])
                    methods.append("human")
                else:
                    log("Human arm omitted. Fewer than eight non-ties.")
    run_analysis(rd, cases, c, sim, methods)
    z = bundle.pack(rd)
    log("Report:", rd / "report.html")
    log("Verified result ZIP:", z)
    return z


def main():
    os.chdir(ROOT)
    os.umask(0o077)
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Use Python 3.10+ without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "demo",
            "all",
            "pilot",
            "study",
            "setup",
            "doctor",
            "status",
            "replay",
            "pack",
            "verify",
            "test",
            "plan",
            "devices",
        ],
    )
    parser.add_argument(
        "arg", nargs="?", help="Run name for replay/status/pack, ZIP for verify, or profile for plan"
    )
    parser.add_argument(
        "--tag", default="", help="Name a separate replication, letters and numbers only"
    )
    fleet.plan_arguments(parser)
    args = parser.parse_args()
    offline = fleet.offline_devices(parser, args)
    if args.tag and not re.fullmatch("[a-zA-Z0-9_-]{1,40}", args.tag):
        parser.error("invalid tag")
    suffix = "-" + args.tag if args.tag else ""
    cmd = args.command
    if cmd == "devices":
        return fleet.show_devices()
    if cmd == "verify":
        if not args.arg:
            parser.error("verify needs a results ZIP")
        log("Verified files:", bundle.verify(args.arg))
        return
    if cmd == "test":
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=True)
        return
    if cmd == "plan":
        for name in [args.arg] if args.arg else ["pilot", "study"]:
            if name not in ("pilot", "study"):
                parser.error("profile must be pilot or study")
            from pivot.design import workloads

            c = read("configs/" + name + ".json")
            validate(c)
            c["devices"] = offline
            n = len(offline) * len(c["configs"]) * len(workloads(c)) * c["repeats"]
            add = (
                len(layout.primary_ids(c))
                * len(c["configs"])
                * len(workloads(confirm_config(c)))
                * (c["repeats"] - c["probe_reps"])
            )
            log(name, add, "additional confirmation waves")
            log(
                name,
                n,
                "measured waves across all GPUs, plus",
                n // c["repeats"],
                "warmups.",
                len(c["seeds"]),
                "training seed(s).",
            )
        return
    if cmd in ["replay", "pack", "status"]:
        if not args.arg or not re.fullmatch("[a-zA-Z0-9_-]{1,80}", args.arg):
            parser.error("supply a run name")
        rd = ROOT / "runs" / args.arg
        if cmd == "replay":
            bundle.reproduce(rd)
            log("Recomputed every reward and table from recorded data. Checks passed.")
            return
        if cmd == "pack":
            log("Result ZIP:", bundle.pack(rd))
            return
        for f in sorted(rd.glob("_host/*/*/*.status")):
            log(f.relative_to(rd), canon(read(f)))
        if (rd / "manifest.json").is_file() and read(rd / "manifest.json").get("simulated"):
            log("Simulated scores. No training required. Report present", (rd / "report.html").is_file())
        else:
            log("Completed fits", len(list(rd.glob("fits/*/*/finished.json"))),
                "report present", (rd / "report.html").is_file())
        if fleet.target() and not args.arg.startswith("demo") and not (rd / "report.html").exists():
            worker = fleet.Remote()
            for stage in ["measure", "votes", "confirm"]:
                log("remote", stage, canon(worker.status(rd.name, stage)))
        return
    if args.arg:
        parser.error("unexpected argument")
    if cmd == "demo":
        run("demo", suffix, devices=offline)
        return
    with lock(".local/coordinator.lock"):
        if os.getenv("PIVOT_TRAIN_GPUS"):
            parser.error("Use PIVOT_TRAIN_GPU for Study 1. Multiple fit workers require Study 2.")
        hardware.trainer()
        remote, machines = fleet.prepare(cmd != "doctor")
        info = policy_setup.prepare(install=cmd != "doctor")
        policy = {k: v for k, v in info.items() if k not in {"executable", "model"}}
        if cmd in ("setup", "doctor"):
            log("Preflight passed.")
            return
        for profile in ["pilot", "study"] if cmd == "all" else [cmd]:
            run(profile, suffix, remote, machines, policy)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(
            "Local run interrupted. Detached remote stages can finish. Rerun the same command to resume."
        )
    except Exception as e:
        import traceback

        traceback.print_exc()
        sys.exit(
            f"PIVOT stopped: {e}\nNo fallback GPU was selected. See README.md and docs/INSTALL.md."
        )
