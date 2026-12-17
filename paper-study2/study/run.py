#!/usr/bin/env python3
"""PIVOT 2 coordinator. No provisioned account, cloud GPU, or API token required."""

import argparse
import os
import re
import sys
import subprocess
from pivot import tasks, workflow, scale, fleet, bundle, layout, hardware
from pivot.design import synthetic, confirm_config
from pivot.common import ROOT, read, save, freeze, filehash, write, write_rows, lock, log, seed


def schedule(c):
    n, m, t = len(c["configs"]), len(c["blocks"]), sum(x["split"] == "test" for x in c["blocks"])
    return (
        f"{m - t} train and {t} test blocks, {n} configurations. "
        f"{len(layout.all_ids(c)) * n * m * 2 * c['repeats']:,} initial and {len(layout.primary_ids(c)) * n * t * (c['repeats'] - c['probe_reps']):,} confirmation waves. "
        f"{len(list(workflow.schedule(c)))} model jobs including frozen base scores."
    )


def verify_outputs(rd):
    log("Recomputing from raw waves, saved labels and model logits …")
    found = bundle.replay(rd)
    log(
        "Verified offline replay. Primary difference",
        round(found["estimate"], 6),
        "(SIMULATED DATA)" if rd.name == "demo" else "(fixed workloads)",
    )
    return found


def show(rd):
    if not (rd / "manifest.json").exists():
        print("No initialized run yet. Check the launcher log for setup progress.")
        return
    c = read(rd / "config.json")
    jobs = list(workflow.schedule(c))
    done = sum((rd / "fits" / s / a / str(k) / "finished.json").is_file() for s, a, k in jobs)
    print(schedule(c))
    for n in ("waves.jsonl.digest", "confirm.jsonl.digest", "report.html"):
        print(n, "complete" if (rd / n).exists() else "pending")
    if read(rd / "manifest.json").get("simulated"):
        print("Simulated scores. No training required.")
    else:
        print("Model jobs", done, "/", len(jobs))
    print("ZIP", ROOT / "return" / ("PIVOT2-" + rd.name + "-results.zip"))


def provision(install=True):
    trainers = hardware.trainers()
    remote, machines = fleet.prepare(install)
    policies = scale.prepare(install, gpus=trainers)
    return remote, machines, policies, trainers


def preflight(trainers):
    return {g["id"]: scale.preflight(gpu=g) for g in trainers}


def once(rd, c, sim):
    remote = None
    trainers = []
    if sim:
        machines = policies = {}
    else:
        remote, machines, policies, trainers = provision()
        c["devices"] = layout.from_machines(machines)
        tasks.check(c)
    manifest = bundle.manifest(rd, c, sim, machines, policies)
    rd.mkdir(parents=True, exist_ok=True)
    freeze(rd / "config.json", c)
    freeze(rd / "manifest.json", manifest)
    if not sim and not (rd / "preflight.json").is_file():
        peak = preflight(trainers)
        # Isolated warm-up uses fresh shapes disjoint from the recorded workload pool.
        sub = rd.with_name("smoke-" + rd.name)
        smoke = dict(
            c,
            seed=seed("PIVOT2-warmup"),
            blocks=[
                dict(name="quick0", split="train", preview=[144, 12, 1], target=[384, 16, 3]),
                dict(name="quick1", split="test", preview=[176, 12, 2], target=[640, 16, 5]),
            ],
            repeats=2,
            probe_reps=1,
            configs=[c["configs"][i] for i in [6, 7, 10]],
        )
        freeze(sub / "config.json", smoke)
        log("Warm-up on selected devices. These observations never enter the analysis.")
        smoke_data = fleet.measure(remote, machines, sub)
        workflow.verify_data(smoke_data, smoke)
        save(rd / "preflight.json", dict(peak_bytes=peak, smoke_waves=len(smoke_data)))

    def observe(stage):
        second = stage == "confirm"
        name = "confirm.jsonl" if second else "waves.jsonl"
        p = rd / name
        if (rd / (name + ".digest")).exists():
            return bundle.checked(rd, name)
        if sim:
            data = synthetic(confirm_config(c) if second else c)
        else:
            data = fleet.measure(remote, machines, rd, stage)
        workflow.verify_data(data, c, second, sim)
        write_rows(p, data)
        save(rd / (name + ".digest"), bundle.seal(rd, name))
        return data

    log(rd.name, schedule(c))
    w = workflow.Work(rd, c, observe("measure"), sim)

    def emit(name, s):
        if name not in bundle.OUTPUTS:
            raise ValueError(name)
        write(rd / name, s)

    w.metadata(emit)
    log("Matched training labels", w.flips)
    # No model fitting on a GPU while its measurements are being timed.
    extra = observe("confirm")
    w.train(trainers)
    if manifest["plan"] != bundle.plan():
        raise RuntimeError("Source or plan changed mid-run. Restore the original files.")
    log("Analyzing paired decisions, prices, held-out configurations and controls.")
    w.analyze(extra, emit)
    del w, extra
    verify_outputs(rd)
    log("Report:", rd / "report.html")
    log("Verified result ZIP:", bundle.pack(rd))


def main():
    os.chdir(ROOT)
    os.umask(0o077)
    if sys.version_info < (3, 10) or not __debug__:
        raise SystemExit("Use Python 3.10+ without -O")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command",
        choices="plan devices test demo setup doctor all study status replay verify pack".split(),
        nargs="?",
        default="plan",
    )
    p.add_argument("argument", nargs="?")
    p.add_argument("--tag", default="", help="Distinct storage only, does not change the seed")
    fleet.plan_arguments(p)
    a = p.parse_args()
    offline = fleet.offline_devices(p, a)
    if not re.fullmatch("[a-zA-Z0-9_-]{0,32}", a.tag):
        p.error("bad tag")
    cmd = a.command
    if cmd == "devices":
        return fleet.show_devices()
    if cmd == "verify":
        if not a.argument:
            p.error("pass path to a ZIP")
        log("Verified files", bundle.verify(a.argument))
        return
    if a.argument and cmd not in ["status", "replay", "pack"]:
        p.error("unexpected argument")
    if a.argument and not re.fullmatch(r"demo|study2(?:-[a-zA-Z0-9_-]{1,32})?", a.argument):
        p.error("use study2 or demo")
    run = a.argument or ("demo" if cmd == "demo" else "study2" + ("-" + a.tag if a.tag else ""))
    rd = ROOT / "runs" / run
    if cmd == "plan":
        print(schedule(dict(tasks.config(), devices=offline)))
        print("Protocol SHA256:", filehash(ROOT / "docs/PROTOCOL.md"))
        print("Study code and plan:", bundle.plan())
        return
    if cmd == "test":
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=True)
        return
    if cmd == "status":
        show(rd)
        return
    if cmd == "replay":
        verify_outputs(rd)
        return
    with lock(ROOT / ".local/coordinator.lock"):
        if cmd == "pack":
            verify_outputs(rd)
            log("Verified result ZIP:", bundle.pack(rd))
            return
        if cmd in ("setup", "doctor"):
            *_, trainers = provision(cmd == "setup")
            log("Policy fit/reload test peak bytes", preflight(trainers))
            return
        # With a completed archive no network, installation or GPU call is needed.
        if (rd / "report.html").is_file():
            if cmd == "demo" and read(rd / "config.json")["devices"] != offline:
                raise ValueError("Demo layout changed. Use a clean project or move runs/demo aside.")
            verify_outputs(rd)
            log("Verified result ZIP:", bundle.pack(rd))
            return
        c = tasks.config(cmd == "demo")
        if cmd == "demo":
            c["devices"] = offline
        once(rd, c, cmd == "demo")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Rerun from this directory. Detached remote work may continue.")
    except Exception as exc:
        log("PIVOT2 stopped. No fallback GPU was selected.", exc)
        raise
