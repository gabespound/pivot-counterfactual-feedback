"""Select visible hardware, assign anonymous study roles, and run each measurement grid."""
from __future__ import annotations

import concurrent.futures as cf
import os
import re
import threading
from pathlib import Path

from . import hardware, layout, node, setup_host
from .common import ROOT, canon, log, read, sourcehash
from .design import confirm_config, ensure_hardware_completeness, validate
from .transport import Remote, target


def show_devices():
    """Inventory only. No provisioning, SSH or network access."""
    cards = hardware.inventory()
    if not cards:
        log("No supported local GPU detected. Use demo for a CPU-only trial.")
        return
    for g in cards:
        log(g["id"], g["name"], g["bdf"], g["backend"],
            "training:", g.get("training_backend") or "unavailable", "memory MiB:", g.get("vram_mib"))
    log("Select local inventory IDs with PIVOT_GPUS. Transfer IDs must be in that selection.")


def _verify(machines):
    if set(machines) not in ({"local"}, {"local", "remote"}):
        raise ValueError("Unexpected measurement hosts")
    code = sourcehash()
    models = set()
    for role, host in machines.items():
        if host["role"] != role or host["source"] != code:
            raise RuntimeError(f"Invalid {role} role or code hash")
        setup_host.verify_study_artifacts(host, role)
        models.add(host["model_sha256"])
        cards = host["gpus"]
        if not cards or len({g["bdf"] for g in cards}) != len(cards):
            raise RuntimeError(f"Missing or duplicate physical GPU on {role}")
    if len(models) != 1:
        raise RuntimeError("All hosts must use the same GGUF file")
    return layout.from_machines(machines)


def prepare(install=True):
    """Bind physical devices before building software or running any workloads."""
    selected = {"local": hardware.discover()}
    remote = Remote() if target() else None
    if remote:
        remote.deploy()
        selected["remote"] = remote.selected()
    maps = layout.bind(selected, {
        "local": os.getenv("PIVOT_TRANSFER_GPUS", ""),
        "remote": os.getenv("PIVOT_REMOTE_TRANSFER_GPUS", ""),
    })
    os.environ["PIVOT_DEVICE_MAP"] = canon(maps["local"])
    if remote:
        remote.env["PIVOT_DEVICE_MAP"] = canon(maps["remote"])
    if install:
        with cf.ThreadPoolExecutor(1) as pool:
            pending = pool.submit(remote.setup) if remote else None
            setup_host.prepare("local", jobs=int(os.getenv("PIVOT_JOBS", "4")))
            if pending:
                pending.result()
    machines = {"local": node.inventory("local")[0]}
    if remote:
        machines["remote"] = remote.doctor()
    _verify(machines)
    for host, devices in selected.items():
        live = machines[host]["gpus"]
        if len(devices) != len(live):
            raise RuntimeError(f"Selected device count changed on {host}")
        for card, bound in zip(devices, live, strict=True):
            if (card["bdf"] != bound["bdf"] or card["name"] != bound["name"]
                    or card["backend"] != bound["backend"]
                    or any(bound[k] != v for k, v in maps[host][card["id"]].items())):
                raise RuntimeError(f"Selected devices changed during setup on {host}")
            log(host, card["id"], "->", bound["id"], bound["role"], bound["name"], bound["backend"])
    return remote, machines


def measure(remote, machines, rd, stage="measure"):
    """Run all selected devices, reserving follow-up work for primary devices."""
    rd = Path(rd).resolve()
    if stage not in ("measure", "confirm", "votes"):
        raise ValueError("Unexpected measurement phase")
    if (Path.cwd().resolve() != ROOT or rd.parent != ROOT / "runs"
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", rd.name)):
        raise ValueError("Expected a project runs/<id> directory")
    c = read(rd / "config.json")
    validate(c)
    if _verify(machines) != c["devices"]:
        raise ValueError("Changed study device roles")
    active = [role for role, machine in machines.items()
              if stage == "measure" or any(g["role"] == "primary" for g in machine["gpus"])]
    if "remote" in active and not remote:
        raise RuntimeError("This run needs its configured remote host")
    log("Phase", stage, "on", len(layout.all_ids(c) if stage == "measure"
                                     else layout.primary_ids(c)), "GPU(s)")
    stop = remote.cancel if remote else threading.Event()
    data = []
    with cf.ThreadPoolExecutor(max_workers=len(active)) as pool:
        pending = {}
        for role in active:
            if role == "remote":
                job = pool.submit(remote.job, rd, stage, machines[role])
            else:
                job = pool.submit(node.phase, role, rd.name, stage, cancel=stop)
            pending[job] = role
        try:
            for job in cf.as_completed(pending):
                data.extend(job.result())
                if (pending[job] == "local"
                        and read(rd / "_host/local/inventory.json") != machines["local"]):
                    raise RuntimeError("Local hardware or software changed during the run")
        except BaseException:
            stop.set()
            raise
    if stage == "votes":
        return sorted(data, key=lambda row: row["case_id"])
    if stage == "confirm":
        ensure_hardware_completeness(data, confirm_config(c), layout.primary_ids(c))
    else:
        ensure_hardware_completeness(data, c, layout.all_ids(c))
    return sorted(data, key=lambda r: (r["gpu"], r["config"], r["workload"], r["rep"]))

def plan_arguments(parser):
    parser.add_argument("--gpus", type=int, help="total devices for offline plan or demo")
    parser.add_argument("--transfer", type=int, help="how many offline devices to hold out")


def offline_devices(parser, args):
    if args.command not in {"plan", "demo"}:
        if args.gpus is not None or args.transfer is not None:
            parser.error("--gpus and --transfer are for plan/demo. Use PIVOT_GPUS for hardware.")
        return None
    if args.command == "demo" and args.gpus is None and args.transfer is None:
        return layout.synthetic_devices()
    try:
        return layout.synthetic_devices(args.gpus if args.gpus is not None else 1,
                                        args.transfer if args.transfer is not None else 0)
    except ValueError as exc:
        parser.error(str(exc))
