"""Host-local measurement and voting. No listening sockets except private llama-server."""

import argparse
import concurrent.futures as futures
import platform
import random
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from . import bench, hardware, setup_host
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


def inventory(role):
    host = read(".local/host.json")
    setup_host.verify_study_artifacts(host, role)
    for key in ("server", "model"):
        if filehash(host[key]) != host[key + "_sha256"]:
            raise RuntimeError("host artifact changed: " + key)
    cards = hardware.discover(role)

    def check(gpu):
        device = hardware.verify(gpu, host["server"])
        return gpu, device

    with futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
        verified = list(pool.map(check, cards))
    helptext = subprocess.run(
        [host["server"], "--help"],
        env=hardware.gpu_env(cards[0]),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=45,
        check=True,
    ).stdout
    for flag in ["--fit", "--cache-ram", "--no-cache-prompt", "--no-webui", "--flash-attn"]:
        if flag not in helptext:
            raise RuntimeError("Need newer pinned llama-server supporting " + flag)
    manifest = {
        k: host.get(k)
        for k in [
            "role",
            "backend",
            "server_sha256",
            "model_sha256",
            "model_revision",
            "model_repo",
            "llama_commit",
            "llama_tag",
            "build_flags",
            "tool_versions",
        ]
    }
    manifest.update(
        kernel=platform.release(),
        python=platform.python_version(),
        source=sourcehash(),
        gpus=[{k: v for k, v in g.items() if k != "uuid"} for g in cards],
    )
    return manifest, host, verified


def phase(role, run, stage, cancel=None):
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
                        host["server"],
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

            for job in jobs:
                if not re.fullmatch("[a-z0-9-]+", job["case_id"]):
                    raise ValueError("bad id")
            todo = [r for r in jobs if not cache(r).exists()]
            count = len(jobs) - len(todo)
            progress(g, count, len(jobs), "critic")
            if todo:
                options = dict(name="votes", batch=2048, ubatch=512, lanes=4, flash="off")
                with bench.served(
                    host["server"],
                    host["model"],
                    dev,
                    hardware.gpu_env(g),
                    options,
                    1536,
                    str(folder / "critic.log"),
                ) as url:
                    for row in run_queue(url, todo, options["lanes"]):
                        row["judge_gpu"] = g["id"]
                        if not re.fullmatch("[a-z0-9-]+", row["case_id"]):
                            raise ValueError("bad response ID")
                        save(cache(row), row)
                        count += 1
                        progress(g, count, len(jobs), "critic")
            progress(g, len(jobs), len(jobs), "done")
            return [read(cache(j)) for j in jobs]

        with futures.ThreadPoolExecutor(max_workers=len(verified)) as pool:
            if stage in ("measure", "confirm"):
                if role == "desktop":
                    result = sweep(*verified[0])
                    jobs = []
                else:
                    result = []
                    jobs = [pool.submit(sweep, g, dev) for g, dev in verified]
            else:
                if role != "cluster":
                    raise ValueError("The desktop is reserved for training during voting.")
                result = []
                tasks = rows(rd / "public.jsonl")
                paired = {}
                for r in tasks:
                    paired.setdefault(r["case_id"].removesuffix("-hint"), []).append(r)
                groups = list(paired.values())
                rng = random.Random(c["seed"])
                rng.shuffle(groups)
                for group in groups:
                    rng.shuffle(group)
                # Two shares for each XTX, one for each VII. No client is sent private outcomes.
                sched = [
                    i
                    for i, (g, dev) in enumerate(verified)
                    for _ in range(2 if g["family"] == "xtx" else 1)
                ]
                jobs = [
                    pool.submit(
                        vote,
                        g,
                        dev,
                        [
                            r
                            for k, group in enumerate(groups)
                            if sched[k % len(sched)] == i
                            for r in group
                        ],
                    )
                    for i, (g, dev) in enumerate(verified)
                ]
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
    p.add_argument("role", choices=["cluster", "desktop"])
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
