"""Desktop SSH transport. Only project source, public incident prompts and measurements move."""

import gzip
import io
import json
import os
import re
import secrets
import shlex
import subprocess
import tarfile
import threading

from .common import (
    ROOT,
    filehash,
    log,
    sourcehash,
    write,
)


def target():
    return os.environ.get("PIVOT_CLUSTER", "gpu-cluster")


class Remote:
    def __init__(self):
        self.cancel = threading.Event()
        host = target()
        if not re.fullmatch(r"(?:[a-zA-Z0-9_.][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*", host):
            raise ValueError("PIVOT_CLUSTER must be an SSH alias or user@host")
        self.base = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=12",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=4",
            "-o",
            "Compression=no",
            host,
        ]
        tag = ROOT / ".local/workspace"
        if not tag.exists():
            write(tag, secrets.token_hex(6))
        unique = tag.read_text()
        if not re.fullmatch("[a-f0-9]{12}", unique):
            raise ValueError("bad workspace identifier")
        self.dir = ".local/share/pivot2-" + sourcehash()[:12] + "-" + unique

    def run(self, cmd, data=b"", at_root=False, timeout=120, retry=False):
        shell = (
            "umask 077; unset PYTHONPATH PYTHONHOME; export PYTHONNOUSERSITE=1; "
            + ("" if at_root else f"cd {self.dir} && ")
            + cmd
        )
        limit = 12 if retry else 1
        for attempt in range(limit):
            try:
                res = subprocess.run(
                    self.base + [shell],
                    input=data,
                    stdout=subprocess.PIPE,
                    timeout=timeout,
                    check=False,
                )
                if res.returncode == 0:
                    return res.stdout
                if res.returncode != 255:
                    raise RuntimeError(f"Cluster command failed ({res.returncode}): {cmd[:190]}")
            except subprocess.TimeoutExpired:
                if not retry:
                    raise
            if attempt + 1 < limit:
                log("SSH interrupted. Remote jobs are detached, retrying …")
                if self.cancel.wait(min(30, 3 * (attempt + 1))):
                    raise RuntimeError("Local coordinator stopped.")
        raise RuntimeError(
            "Cannot reach cluster via key-based SSH. Check PIVOT_CLUSTER. Rerun to reconnect."
        )

    def deploy(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for src in sorted((ROOT / "pivot").glob("*.py")):
                tf.add(src, arcname="pivot/" + src.name, recursive=False)
        self.run(
            f"mkdir -p {self.dir} && cd {self.dir} && tar -xzf -",
            buf.getvalue(),
            at_root=True,
            retry=True,
        )
        actual = (
            self.run("python3 -c 'from pivot.common import sourcehash; print(sourcehash())'")
            .decode()
            .strip()
        )
        if actual != sourcehash():
            raise RuntimeError(
                "Remote source hash mismatch. Check non-interactive SSH startup output."
            )

    def setup(self, previous=None):
        cmd = [
            "python3",
            "-m",
            "pivot.setup_host",
            "--role",
            "cluster",
            "--jobs",
            str(int(os.environ.get("PIVOT_JOBS", "6"))),
        ]
        for flag, key in [("--server", "PIVOT_CLUSTER_SERVER"), ("--model", "PIVOT_CLUSTER_MODEL")]:
            if os.environ.get(key):
                cmd.extend([flag, os.environ[key]])
        if previous:
            cmd.extend(["--previous", previous])
        self.run(shlex.join(cmd), timeout=4 * 3600)

    def doctor(self):
        return json.loads(self.run("python3 -m pivot.node doctor cluster", retry=True, timeout=210))

    def job(self, rd, stage, inventory):
        if not re.fullmatch("[a-zA-Z0-9_-]{1,80}", rd.name) or stage not in [
            "measure",
            "votes",
            "confirm",
        ]:
            raise ValueError("Invalid study path")
        sub = "runs/" + rd.name
        for name in ["config.json", "public.jsonl"] if stage == "votes" else ["config.json"]:
            command = "python3 -c " + shlex.quote(
                f"import sys; from pathlib import Path; from pivot.common import write; "
                f'p=Path("{sub}/{name}"); b=sys.stdin.buffer.read(); '
                f'(p.read_bytes()==b or sys.exit("Remote input changed. Choose a new tag.")) if p.exists() else write(p,b.decode())'
            )
            self.run(command, (rd / name).read_bytes(), retry=True)

        def call(op):
            return json.loads(
                self.run(f"python3 -m pivot.node {op} cluster {rd.name} {stage}", retry=True)
            )

        state = call("launch")
        last = None
        while True:
            prog = "  ".join(
                f"{key} {s['done']}/{s['total']}" + (f"({s['pct']}%)" if s.get("pct") else "")
                for key, s in sorted(state["progress"].items())
            )
            if prog and prog != last:
                log("cluster", stage, prog)
                last = prog
            if "done" in state:
                break
            if "failed" in state:
                raise RuntimeError("Cluster " + stage + ": " + state["failed"]["message"])
            if not state["active"]:
                raise RuntimeError(
                    "Worker stopped. Inspect ~/"
                    + self.dir
                    + "/"
                    + sub
                    + "/_host/cluster/"
                    + stage
                    + "/launcher.log then rerun"
                )
            if self.cancel.wait(8):
                raise RuntimeError("Local coordinator stopping. Remote job may continue.")
            state = call("status")
        if state["done"].get("source") != sourcehash():
            raise RuntimeError("Cluster code changed")
        expected = dict(
            config=filehash(rd / "config.json"),
            source=sourcehash(),
            tasks=filehash(rd / "public.jsonl") if stage == "votes" else None,
        )
        if (
            json.loads(self.run(f"cat {sub}/_host/cluster/{stage}/inputs.json", retry=True))
            != expected
        ):
            raise RuntimeError("Source or input change detected, choose another --tag.")
        if json.loads(self.run(f"cat {sub}/_host/cluster/inventory.json", retry=True)) != inventory:
            raise RuntimeError("Cluster hardware or software changed. Choose another --tag.")
        content = gzip.decompress(
            self.run(f"gzip -c {sub}/_host/cluster/{stage}/results.jsonl", timeout=300, retry=True)
        )
        import hashlib

        if hashlib.sha256(content).hexdigest() != state["done"]["sha256"]:
            raise RuntimeError("Cluster transfer hash mismatch")
        return [json.loads(x) for x in content.splitlines()]

    def status(self, name, stage):
        if not re.fullmatch("[a-zA-Z0-9_-]{1,80}", name) or stage not in {
            "measure",
            "votes",
            "confirm",
        }:
            raise ValueError("Invalid study path")
        return json.loads(self.run(f"python3 -m pivot.node status cluster {name} {stage}"))
