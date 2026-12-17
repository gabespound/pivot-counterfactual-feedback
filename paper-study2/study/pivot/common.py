"""Portable immutable records. Keep temporary files on the destination filesystem."""

import contextlib
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SLOTS = ["xtx1", "xtx2", "xtx3", "vii1", "vii2", "vii3", "vii4", "rtx3080"]


def canon(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x):
    return hashlib.sha256(canon(x).encode()).hexdigest()


def filehash(p):
    m = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            m.update(b)
    return m.hexdigest()


def sourcehash():
    return digest({f.name: filehash(f) for f in sorted((ROOT / "pivot").glob("*.py"))})


def seed(*args):
    return int(digest(args)[:8], 16) % 2147483647


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(p, s):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name("." + p.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with t.open("w", encoding="utf-8") as fp:
            fp.write(s)
            fp.flush()
            os.fsync(fp.fileno())
        t.replace(p)
    finally:
        t.unlink(missing_ok=True)


def save(p, x):
    write(p, canon(x) + "\n")


def write_rows(p, rows):
    write(p, "".join(canon(x) + "\n" for x in rows))


def rows(p):
    with Path(p).open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def freeze(p, x):
    if Path(p).exists():
        if read(p) != x:
            raise RuntimeError(f"Inputs changed at {p}. Use a new --tag for a clean run.")
    else:
        save(p, x)


@contextlib.contextmanager
def lock(path):
    import fcntl

    Path(path).parent.mkdir(exist_ok=True, parents=True)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"Another PIVOT worker owns {path}. Wait for it to finish.") from None
        yield


def log(*s):
    print(time.strftime("%H:%M:%S"), *s, file=sys.stderr, flush=True)
