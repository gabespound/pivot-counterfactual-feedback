#!/usr/bin/env python3
"""PIVOT paired deployment decision study. See README.md for the runbook."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
from pathlib import Path

from pivot import bundle
from pivot.common import (
    ROOT,
    SLOTS,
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
from pivot.transport import Remote


def check_hardware(remote, prepare):
    from pivot import hardware, node, policy_setup, setup_host

    local = hardware.discover("desktop")
    log("RTX 3080 detected. Checking SSH and seven AMD PCI devices.")
    log("Private remote project directory: ~/" + remote.dir)
    remote.deploy()
    remote.run("python3 -c \"from pivot.hardware import discover; discover('cluster')\"")
    if prepare:
        with cf.ThreadPoolExecutor(3) as pool:
            a = pool.submit(remote.setup)
            b = pool.submit(
                setup_host.prepare,
                "desktop",
                server=os.getenv("PIVOT_DESKTOP_SERVER"),
                model=os.getenv("PIVOT_DESKTOP_MODEL"),
                jobs=int(os.environ.get("PIVOT_JOBS", "4")),
            )
            d = pool.submit(policy_setup.prepare)
            for task in cf.as_completed([a, b, d]):
                task.result()
    with cf.ThreadPoolExecutor(2) as pool:
        cluster = pool.submit(remote.doctor)
        desktop = node.inventory("desktop")[0]
        amd = cluster.result()
    if desktop["model_sha256"] != amd["model_sha256"]:
        raise RuntimeError("Desktop and cluster GGUF files differ")
    if desktop["source"] != amd["source"]:
        raise RuntimeError("Desktop and cluster source files differ")
    if sorted(g["id"] for g in amd["gpus"] + desktop["gpus"]) != sorted(SLOTS):
        raise RuntimeError("GPU inventory mismatch")
    py = ROOT / ".local/venv/bin/python"
    pol = read(".local/policy.json")
    env = hardware.gpu_env(local[0])
    subprocess.run(
        [
            str(py),
            "-c",
            "from pivot.adapter import _check_gpu; import torch; _check_gpu(torch); print(torch.cuda.get_device_name(0))",
        ],
        env=env,
        check=True,
    )
    manifest = dict(desktop=desktop, cluster=amd, policy={k: v for k, v in pol.items() if k != "model"})
    for g in amd["gpus"] + desktop["gpus"]:
        log(g["id"], g["bdf"], g["name"], g["vram_mib"], "MiB", g.get("driver"))
    return manifest


def overlap(remote, worker, local):
    with cf.ThreadPoolExecutor(1) as pool:
        future = pool.submit(worker)
        try:
            value = local()
            return value, future.result()
        except BaseException:
            remote.cancel.set()
            raise


def run(profile, tag, remote=None, machines=None):
    from pivot import node

    sim = profile == "demo"
    rd = ROOT / "runs" / (profile + tag)
    rd.mkdir(exist_ok=True, parents=True)
    c = read("configs/" + ("pilot" if sim else profile) + ".json")
    validate(c)
    manifest = dict(
        simulated=sim,
        study_id=rd.name,
        source=sourcehash(),
        config_digest=digest(c),
        launcher=filehash(ROOT / "run.py"),
        plan=filehash("docs/PROTOCOL.md"),
        machines=machines or {},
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
            log("Starting matched measurements on all eight devices.")
            desktop, amd = overlap(
                remote,
                lambda: remote.job(rd, "measure", machines["cluster"]),
                lambda: node.phase("desktop", rd.name, "measure"),
            )
            data = desktop + amd
            ensure_hardware_completeness(data, c)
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
        write_rows(
            rd / "confirm.jsonl", [x for x in synthetic(confirm_config(c)) if x["gpu"] != "rtx3080"]
        )
    if not sim:
        methods = ["base", *PRIMARY, "bandit"]
        log("Training on the 3080 while the seven AMD cards generate blind judgments.")

        def cluster_followup():
            if not (rd / "votes.jsonl").exists():
                result = remote.job(rd, "votes", machines["cluster"])
                check_votes(result, cases)
                write_rows(rd / "votes.jsonl", sorted(result, key=lambda x: x["case_id"]))
            if not (rd / "confirm.jsonl").exists():
                log("Remeasuring test targets independently on all seven AMD cards.")
                new = remote.job(rd, "confirm", machines["cluster"])
                ensure_hardware_completeness(new, confirm_config(c), SLOTS[:-1])
                write_rows(rd / "confirm.jsonl", new)

        overlap(remote, cluster_followup, lambda: train_arms(rd, c, methods))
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
        ],
    )
    parser.add_argument(
        "arg", nargs="?", help="Run name for replay/status/pack, ZIP for verify, or profile for plan"
    )
    parser.add_argument(
        "--tag", default="", help="Name a separate replication, letters and numbers only"
    )
    args = parser.parse_args()
    if args.tag and not re.fullmatch("[a-zA-Z0-9_-]{1,40}", args.tag):
        parser.error("invalid tag")
    suffix = "-" + args.tag if args.tag else ""
    cmd = args.command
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
            n = 8 * len(c["configs"]) * len(workloads(c)) * c["repeats"]
            add = (
                7
                * len(c["configs"])
                * len(workloads(confirm_config(c)))
                * (c["repeats"] - c["probe_reps"])
            )
            log(name, add, "additional AMD confirmation waves")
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
        log(
            "completed fits",
            len(list(rd.glob("fits/*/*/finished.json"))),
            "report present:",
            (rd / "report.html").exists(),
        )
        if not args.arg.startswith("demo") and not (rd / "report.html").exists():
            r = Remote()
            for stage in ["measure", "votes", "confirm"]:
                log("cluster", stage, canon(r.status(rd.name, stage)))
        return
    if args.arg:
        parser.error("unexpected argument")
    if cmd == "demo":
        run("demo", suffix)
        return
    with lock(".local/coordinator.lock"):
        remote = Remote()
        machines = check_hardware(remote, cmd != "doctor")
        if cmd in ("setup", "doctor"):
            log("Preflight passed.")
            return
        for profile in ["pilot", "study"] if cmd == "all" else [cmd]:
            run(profile, suffix, remote, machines)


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
