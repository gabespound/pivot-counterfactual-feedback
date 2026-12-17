"""Host-local measurement and voting. No listening sockets except private llama-server."""

import argparse
import concurrent.futures as futures
import json
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from . import bench, hardware, layout, setup_host
from .common import (
    canon,
    filehash,
    freeze,
    lock,
    log,
    read,
    rows,
    save,
    seed,
    sourcehash,
    write_rows,
)
from .design import confirm_config, validate, validate_observations, workloads


def _selected_cards():
    """Bind logical study IDs without trusting the mapping for physical attributes."""
    selected = hardware.discover()
    physical = {g["id"] for g in selected}
    if not selected or len(physical) != len(selected) or len({g["bdf"] for g in selected}) != len(selected):
        raise RuntimeError("Missing or duplicate GPU in host selection")
    raw = os.environ.get("PIVOT_DEVICE_MAP")
    if raw is None:
        mapping = layout.bind({"local": selected}, {})["local"]
    else:
        mapping = json.loads(raw)
    if not isinstance(mapping, dict) or set(mapping) != physical:
        raise RuntimeError("PIVOT_DEVICE_MAP does not match the selected GPUs. Check the inventory.")
    # A host may supply only transfer devices when another host runs the primary jobs.
    layout.validate({"devices": list(mapping.values())}, require_primary=False)
    return [dict(g, **mapping[g["id"]]) for g in selected]


def _server(host, gpu):
    return host["servers"][gpu["backend"]]["server"]


def inventory(role="local"):
    host = read(".local/host-v2.json")
    setup_host.verify_study_artifacts(host, role)
    cards = _selected_cards()
    if filehash(host["model"]) != host["model_sha256"]:
        raise RuntimeError("Benchmark model changed. Rerun setup with a verified GGUF.")

    # Validate every selected executable before any is launched, including on mixed hosts.
    selected = {g["backend"]: g for g in cards}
    for backend in selected:
        record = host["servers"].get(backend)
        if record is None:
            raise RuntimeError(f"Run setup for the newly selected {backend} backend.")
        if filehash(record["server"]) != record["server_sha256"]:
            raise RuntimeError(f"Server changed for {backend}. Verify its digest and rerun setup.")

    def check(gpu):
        return gpu, hardware.verify(gpu, _server(host, gpu))

    with futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
        verified = list(pool.map(check, cards))
    for gpu in selected.values():
        helptext = subprocess.run(
            [_server(host, gpu), "--help"],
            env=hardware.gpu_env(gpu),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=45,
            check=True,
        ).stdout
        for flag in ["--fit", "--cache-ram", "--no-cache-prompt", "--no-webui", "--flash-attn"]:
            if flag not in helptext:
                raise RuntimeError(f"{gpu['backend']} llama-server lacks {flag}. Rerun setup.")
    manifest = {
        k: host[k] for k in ("role", "model_sha256", "model_revision", "model_repo")
    }
    public_fields = (
        "id", "family", "role", "name", "backend", "bdf", "driver", "vram_mib",
        "device_name", "driver_version",
    )
    manifest.update(
        kernel=platform.release(),
        python=platform.python_version(),
        source=sourcehash(),
        gpus=[{k: g[k] for k in public_fields if k in g} for g in cards],
        servers={
            backend: {k: v for k, v in host["servers"][backend].items() if k != "server"}
            for backend in selected
        },
    )
    return manifest, host, verified


def _vote_queues(tasks, c):
    """Partition the same public task list across primary GPUs on all hosts."""
    paired = {}
    seen = set()
    for row in tasks:
        key = row["case_id"]
        if not re.fullmatch("[a-zA-Z0-9_-]+", key) or key in seen:
            raise ValueError("Invalid or duplicate case ID")
        seen.add(key)
        paired.setdefault(key.removesuffix("-hint"), []).append(row)
    groups = list(paired.values())
    rng = random.Random(c["seed"])
    rng.shuffle(groups)
    ids = layout.primary_ids(c)
    queues = {key: [] for key in ids}
    for i, group in enumerate(groups):
        rng.shuffle(group)
        queues[ids[i % len(ids)]].extend(group)
    return queues


def phase(role, run, stage, cancel=None):
    if (
        role not in {"local", "remote"}
        or stage not in {"measure", "confirm", "votes"}
        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", run)
    ):
        raise ValueError("Invalid role, stage or study ID")
    if cancel is None:
        cancel = threading.Event()
    rd = Path("runs") / run
    d = rd / "_host" / role / stage
    d.mkdir(parents=True, exist_ok=True)
    with lock(".local/device.lock"):
        manifest, host, verified = inventory(role)
        freeze(rd / "_host" / role / "inventory.json", manifest)
        c = read(rd / "config.json")
        validate(c)
        planned = {g["id"]: g for g in layout.validate(c)}
        for g, _ in verified:
            if planned.get(g["id"]) != {k: g[k] for k in ("id", "family", "role")}:
                raise RuntimeError("Host device assignment differs from study configuration")
        if stage != "measure":
            verified = [(g, dev) for g, dev in verified if g["role"] == "primary"]
            if not verified:
                raise RuntimeError(f"This host has no primary devices for {stage}")
        if stage == "confirm":
            c = confirm_config(c)
        freeze(
            d / "inputs.json",
            dict(
                config=filehash(rd / "config.json"),
                source=sourcehash(),
                tasks=filehash(rd / "public.jsonl") if stage == "votes" else None,
            ),
        )
        for f in ["error.txt", "failed.json"]:
            (d / f).unlink(missing_ok=True)

        def progress(g, done, total, what, pct=0):
            save(
                d / (g["id"] + ".status"),
                dict(done=done, total=total, working=what, pct=pct, time=time.time()),
            )
            if stage in ("measure", "confirm") or done % 50 == 0 or done == total:
                log(g["id"], stage, done, "/", total, what, f"{pct}%" if pct else "")

        def sweep(g, dev):
            folder = d / g["id"]
            ordered = c["configs"][:]
            random.Random(seed(c["seed"], g["id"], "config")).shuffle(ordered)
            accum = []
            for i, q in enumerate(ordered):
                if cancel.is_set():
                    raise InterruptedError("Measurement stopped by coordinator")
                if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", q["name"]):
                    raise ValueError("Invalid configuration identifier")
                path = folder / (q["name"] + ".jsonl")
                receipt = path.with_suffix(".digest")
                progress(g, i, len(ordered), q["name"])
                if receipt.is_file():
                    if not path.is_file() or read(receipt) != filehash(path):
                        raise ValueError(f"Measurement checkpoint changed: {path}")
                else:
                    last = 0

                    def tick(completed, total, completed_configs=i, config_name=q["name"]):
                        nonlocal last
                        pct = (4 * completed // total) * 25
                        if last < pct < 100:
                            progress(g, completed_configs, len(ordered), config_name, pct)
                            last = pct

                    start = time.time()
                    # Same prompts across cards and configurations. One shuffled, warmed block per launch.
                    result = bench.measure(
                        _server(host, g),
                        host["model"],
                        dev,
                        hardware.gpu_env(g),
                        q,
                        workloads(c),
                        c["repeats"],
                        c["seed"],
                        str(folder / (q["name"] + ".log")),
                        cancel=cancel,
                        progress=tick,
                    )
                    for r in result:
                        r.update(
                            gpu=g["id"], config=q["name"], order=i, started=start, ended=time.time()
                        )
                    write_rows(path, result)
                    save(receipt, filehash(path))
                accum.extend(rows(path))
            validate_observations(accum, c, [g["id"]])
            progress(g, len(ordered), len(ordered), "done")
            return accum

        def vote(g, dev, jobs):
            from .critic import run_queue

            folder = d / g["id"]

            def cache(job):
                return folder / (job["case_id"] + ".json")

            todo = [r for r in jobs if not cache(r).exists()]
            count = len(jobs) - len(todo)
            progress(g, count, len(jobs), "critic")
            if todo:
                pending = {row["case_id"] for row in todo}
                options = dict(name="votes", batch=2048, ubatch=512, lanes=4, flash="off")
                with bench.served(
                    _server(host, g),
                    host["model"],
                    dev,
                    hardware.gpu_env(g),
                    options,
                    1536,
                    str(folder / "critic.log"),
                ) as url:
                    for row in run_queue(url, todo, options["lanes"]):
                        if cancel.is_set():
                            raise InterruptedError("Voting stopped by coordinator")
                        if row["case_id"] not in pending:
                            raise ValueError("Unexpected or duplicate vote response")
                        pending.remove(row["case_id"])
                        row["judge_gpu"] = g["id"]
                        save(cache(row), row)
                        count += 1
                        progress(g, count, len(jobs), "critic")
            answers = [read(cache(j)) for j in jobs]
            for job, row in zip(jobs, answers):
                if row["case_id"] != job["case_id"] or row["judge_gpu"] != g["id"]:
                    raise RuntimeError("Cached vote belongs to another case or judge")
            progress(g, len(jobs), len(jobs), "done")
            return answers

        result = []
        with futures.ThreadPoolExecutor(max_workers=len(verified)) as pool:
            if stage in ("measure", "confirm"):
                jobs = [pool.submit(sweep, g, dev) for g, dev in verified]
            else:
                queues = _vote_queues(rows(rd / "public.jsonl"), c)
                jobs = [pool.submit(vote, g, dev, queues[g["id"]]) for g, dev in verified]
            try:
                for job in futures.as_completed(jobs):
                    result.extend(job.result())
            except BaseException:
                # On one failed card the other sweeps stop at wave boundaries
                # instead of running for hours before surfacing the first error.
                cancel.set()
                raise
        result.sort(key=canon)
        dest = d / "results.jsonl"
        write_rows(dest, result)
        save(d / "done.json", dict(count=len(result), sha256=filehash(dest), source=sourcehash()))
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["doctor", "measure", "confirm", "votes", "status", "launch"])
    p.add_argument("role", choices=["local", "remote"])
    p.add_argument("run", nargs="?")
    p.add_argument("stage", nargs="?")
    args = p.parse_args()
    if args.action == "doctor":
        print(canon(inventory(args.role)[0]))
        return
    if not re.fullmatch("[a-zA-Z0-9_-]{1,80}", args.run or ""):
        raise ValueError("bad run identifier")
    stage = args.stage or args.action
    if stage not in ["measure", "votes", "confirm"]:
        raise ValueError("bad stage")
    d = Path("runs") / args.run / "_host" / args.role / stage
    d.mkdir(parents=True, exist_ok=True)

    def status():
        import fcntl

        with (d / "active.lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                active = False
            except BlockingIOError:
                active = True
        state = {
            "active": active,
            "progress": {s.stem: read(s) for s in sorted(d.glob("*.status"))},
        }
        for key in ["done", "failed"]:
            if (d / (key + ".json")).is_file():
                state[key] = read(d / (key + ".json"))
        return state

    if args.action == "status":
        print(canon(status()))
        return
    if args.action == "launch":
        with lock(d / "launch.lock"):
            state = status()
            if not state["active"] and "done" not in state:
                (d / "failed.json").unlink(missing_ok=True)
                with open(d / "launcher.log", "ab") as dest:
                    p = subprocess.Popen(
                        [sys.executable, "-m", "pivot.node", stage, args.role, args.run],
                        stdin=subprocess.DEVNULL,
                        stdout=dest,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                for _ in range(40):
                    state = status()
                    if state["active"] or "done" in state or "failed" in state:
                        break
                    time.sleep(0.1)
                if not state["active"] and "done" not in state and "failed" not in state:
                    raise RuntimeError(f"Worker failed to start, inspect {d}/launcher.log")
            print(canon(state))
        return
    with lock(d / "active.lock"):
        try:
            phase(args.role, args.run, stage)
        except BaseException as e:
            traceback.print_exc()
            save(d / "failed.json", {"message": str(e)[-1900:]})
            raise


if __name__ == "__main__":
    main()
