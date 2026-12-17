#!/usr/bin/env python3
"""Extract the 11 numerical inputs used by the Lean audit from a study2 ZIP.

The audit reads literal binary64 encodings, plus the predeclared tie ranks.
Only case selection, indexing by semantic action, and tie hashing occur here.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct
from zipfile import ZipFile

BASE = "runs/study2/"
SEEDS = [101, 202, 303, 404, 505]
ACTIONS = ["keep", "ship1", "ship2", "probe1", "probe2", "ask"]
METHODS = ["counterfactual", "terminal"]
MEMBERS = ["cases.jsonl"] + [
    f"fits/1.5B/{arm}/{seed}/predictions.json" for seed in SEEDS for arm in METHODS
]
DIGEST = "0c21ee8fcaf0a251b0ce0d431c8a484bf8ecc3d9d4a802aaef2074ce0f5298af"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def bits(x):
    require(math.isfinite(x), "Non-finite number")
    return int.from_bytes(struct.pack(">d", x), "big")


def priority(unit, action):
    b = json.dumps(["tie", unit, action], separators=(",", ":"), ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:4], "big") % 2147483647


def extract(source, destination):
    cells = defaultdict(list)
    with ZipFile(source) as archive:
        names = archive.namelist()
        manifest = hashlib.sha256()
        for member in MEMBERS:
            name = BASE + member
            require(names.count(name) == 1, "Missing or duplicated " + name)
            h = hashlib.sha256()
            with archive.open(name) as stream:
                for chunk in iter(lambda: stream.read(1048576), b""):
                    h.update(chunk)
            manifest.update((h.hexdigest() + "  " + name + "\n").encode())
        require(manifest.hexdigest() == DIGEST, "Digest mismatch on the 11 audited files")
        print("Audit input manifest SHA-256", DIGEST)
        with archive.open(BASE + "cases.jsonl") as stream:
            for line in stream:
                r = json.loads(line)
                if (r["split"], r["regime"], r["menu"], r["price"]) == (
                    "test", "capacity", "unseen", "center"
                ):
                    cells[r["block"], r["gpu"]].append(r)
        blocks = sorted({b for b, _ in cells})
        devices = list(dict.fromkeys(device for _, device in cells))
        require(devices and len(cells) == len(blocks) * len(devices), "Incorrect primary grid")
        ids = {r["case_id"] for cell in cells.values() for r in cell}
        require(len(ids) == 4 * len(cells), "Case identifiers are incomplete")
        with destination.open("w", encoding="ascii") as out:
            for s, seed in enumerate(SEEDS):
                predictions = [
                    json.loads(archive.read(BASE + f"fits/1.5B/{arm}/{seed}/predictions.json"))
                    for arm in METHODS
                ]
                for b, block in enumerate(blocks):
                    for g, gpu in enumerate(devices):
                        rows = sorted(cells[block, gpu], key=lambda r: r["case_id"])
                        require(len(rows) == 4, "Expected four cases in each cell")
                        for i, r in enumerate(rows):
                            perm = [r["mapping"][letter] for letter in "ABCDEF"]
                            require(set(perm) == set(ACTIONS), "Invalid letter mapping")
                            keys = [priority(r["unit"], a) for a in ACTIONS]
                            require(len(set(keys)) == 6, "Hash tie within a case")
                            fields = [s, b, g, i] + keys + [bits(r["expected"][a]) for a in ACTIONS]
                            for fit in predictions:
                                logits = fit[r["case_id"]]
                                require(len(logits) == 6, "Invalid legal logits")
                                fields.extend(bits(logits[perm.index(a)]) for a in ACTIONS)
                            print(*fields, file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    extract(args.source, args.destination)
