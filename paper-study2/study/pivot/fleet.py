"""Two-host PIVOT2 preflight and reusable measurement stages. No training code."""

from __future__ import annotations

import concurrent.futures as cf
import os
import re
from pathlib import Path

from . import hardware, node, setup_host
from .common import ROOT, SLOTS, log, read, sourcehash
from .design import confirm_config, ensure_hardware_completeness, validate
from .transport import Remote

# v1 study manifest source prefix. The private workspace token comes only
# from the desktop that ran v1. Its server binaries have independent hash pins.
V1_SOURCE_PREFIX = "7334bfa0693b"


def _previous():
    old = Path(os.environ.get("PIVOT_PREVIOUS") or ROOT.parent / "PIVOT").expanduser().resolve()
    stamp = old / ".local/workspace"
    previous_cluster = None
    if stamp.is_file():
        token = stamp.read_text().strip()
        if re.fullmatch(r"[0-9a-f]{12}", token):
            previous_cluster = "../pivot-" + V1_SOURCE_PREFIX + "-" + token
        else:
            log("Ignoring malformed workspace token. Cluster will use local setup.")
    return old, previous_cluster


def _verify(machines):
    ids = []
    for role, slots in (("cluster", SLOTS[:-1]), ("desktop", SLOTS[-1:])):
        host = machines[role]
        setup_host.verify_study_artifacts(host, role)
        if host["source"] != sourcehash():
            raise RuntimeError(f"Source changed on {role}. Resume with the original code.")
        cards = host["gpus"]
        if [g["id"] for g in cards] != slots or len({g["bdf"] for g in cards}) != len(slots):
            raise RuntimeError(f"Unexpected or duplicate PCI devices on {role}")
        ids.extend(g["id"] for g in cards)
    if ids != SLOTS:
        raise RuntimeError("GPU inventory mismatch")


def prepare(install=True):
    """Discover both hosts, optionally install pinned artifacts, and bind each GPU."""
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError("Run preflight from the PIVOT2 project root")
    hardware.discover("desktop")
    remote = Remote()
    log("RTX 3080 detected. Checking SSH and seven AMD PCI devices.")
    log("Private remote project directory: ~/" + remote.dir)
    remote.deploy()
    remote.run("python3 -c \"from pivot.hardware import discover; discover('cluster')\"")
    if install:
        old, previous_cluster = _previous()
        with cf.ThreadPoolExecutor(2) as pool:
            cluster = pool.submit(remote.setup, previous_cluster)
            setup_host.prepare(
                "desktop",
                server=os.getenv("PIVOT_DESKTOP_SERVER"),
                model=os.getenv("PIVOT_DESKTOP_MODEL"),
                jobs=int(os.environ.get("PIVOT_JOBS", "4")),
                previous=old,
            )
            cluster.result()
    with cf.ThreadPoolExecutor(1) as pool:
        cluster = pool.submit(remote.doctor)
        machines = dict(desktop=node.inventory("desktop")[0], cluster=cluster.result())
    _verify(machines)
    for role in ("cluster", "desktop"):
        for g in machines[role]["gpus"]:
            log(g["id"], g["bdf"], g["name"], g["vram_mib"], "MiB", g["driver"])
    return remote, machines


def measure(remote, machines, rd, stage="measure"):
    """Return a complete, sorted measurement grid. Confirmation is AMD only."""
    rd = Path(rd).resolve()
    if stage not in ("measure", "confirm"):
        raise ValueError("Expected measure or confirm")
    if (
        Path.cwd().resolve() != ROOT
        or rd.parent != ROOT / "runs"
        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", rd.name)
    ):
        raise ValueError("Expected a PIVOT2 runs/<id> directory")
    c = read(rd / "config.json")
    validate(c)
    _verify(machines)
    if stage == "confirm":
        log("Independent remeasurement of test targets on seven AMD GPUs")
        data = remote.job(rd, stage, machines["cluster"])
        ensure_hardware_completeness(data, confirm_config(c), SLOTS[:-1])
    else:
        log("Starting matched measurements on all eight devices")
        with cf.ThreadPoolExecutor(1) as pool:
            future = pool.submit(remote.job, rd, stage, machines["cluster"])

            def stop_on_failure(job):
                if job.exception() is not None:
                    remote.cancel.set()

            future.add_done_callback(stop_on_failure)
            try:
                desktop = node.phase("desktop", rd.name, stage, cancel=remote.cancel)
                if read(rd / "_host/desktop/inventory.json") != machines["desktop"]:
                    raise RuntimeError("Desktop inventory changed during measurement")
                data = desktop + future.result()
            except InterruptedError:
                # The remote job signalled a failure. Show its actual error.
                if future.done():
                    future.result()
                remote.cancel.set()
                raise
            except BaseException:
                remote.cancel.set()
                raise
        ensure_hardware_completeness(data, c)
    data.sort(key=lambda r: (r["gpu"], r["config"], r["workload"], r["rep"]))
    return data
