"""Private llama-server lifecycle and synchronized, uncached client wave measurements.

Only call served() with a device and environment returned by pivot.hardware.
All HTTP is direct to loopback, independent of environment proxy configuration.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import random
import re
import secrets
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

_START_TIMEOUT = 300
_REQUEST_TIMEOUT = 600
_LOOPBACK = "127.0.0.1"

# prctl in a separate, single-threaded process avoids preexec_fn deadlocks when
# the coordinator launches several workers. Orphan servers cannot keep running
# after SIGKILL, SSH loss or an unhandled interrupt kills the worker.
_EXEC = """
import ctypes, os, signal, sys
if sys.platform.startswith('linux'):
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        sys.exit('prctl(PR_SET_PDEATHSIG) failed')
    if os.getppid() != int(sys.argv[1]):
        sys.exit('parent worker exited during launch')
os.execvp(sys.argv[2], sys.argv[2:])
"""


class HttpError(RuntimeError):
    def __init__(self, path, status, payload):
        self.status = status
        super().__init__(f"{path}: HTTP {status}: {payload[:360]!r}")


def _json(port, path, body=None, timeout=_REQUEST_TIMEOUT):
    client = http.client.HTTPConnection(_LOOPBACK, port, timeout=timeout)
    try:
        client.request(
            "POST" if body is not None else "GET",
            path,
            body,
            {"Content-Type": "application/json", "Connection": "close"},
        )
        reply = client.getresponse()
        payload = reply.read()
        if reply.status != 200:
            raise HttpError(path, reply.status, payload)
        result = json.loads(payload)
        if not isinstance(result, dict) or "error" in result:
            raise RuntimeError(f"{path}: unexpected server response {payload[:360]!r}")
        return result
    finally:
        client.close()


def _offload(log, device):
    counts = re.findall(r"\boffloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU", log, re.I)
    if not counts or any(int(done) < 1 or int(done) != int(total) for done, total in counts):
        raise RuntimeError(f"full layer offload unconfirmed for {device}: {counts!r}")
    if not re.search(rf"\b{re.escape(device)}\b", log, re.I):
        raise RuntimeError(f"server startup log did not identify selected device {device}")


def _stop(proc):
    # Only the child created by this context. Do not touch existing inference jobs.
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=7)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        proc.kill()
        proc.wait(timeout=7)
        if isinstance(exc, KeyboardInterrupt):
            raise


def _wait_ready(proc, port, alias):
    deadline = time.monotonic() + _START_TIMEOUT
    reason = "no response"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            health = _json(port, "/health", timeout=2)
            if health.get("status") == "ok":
                models = _json(port, "/v1/models", timeout=3).get("data", [])
                # Check the nonce before sending prompts. Another process can
                # acquire the port between discovery and bind.
                if not any(
                    m.get("id") == alias or alias in (m.get("aliases") or []) for m in models
                ):
                    raise ValueError("model alias mismatch, possible local port collision")
                return
            reason = str(health)[:150]
        except (OSError, http.client.HTTPException, RuntimeError) as err:
            reason = str(err)
        time.sleep(0.2)
    raise RuntimeError(f"llama-server readiness timed out: {reason}")


@contextmanager
def served(server, model, device, env, config, ctx_per_slot, log_path):
    """Yield this worker's private server URL, always reclaim its process."""
    if device not in {"Vulkan0", "CUDA0"}:
        raise ValueError(f"expected a single verified backend device, got {device!r}")
    if device == "CUDA0":
        if not re.fullmatch(r"GPU-[a-fA-F0-9-]{36}", env.get("CUDA_VISIBLE_DEVICES", "")):
            raise ValueError("verify and isolate one CUDA device by GPU UUID before serving")
    elif not re.fullmatch(r"pci-[a-fA-F0-9_]+!", env.get("DRI_PRIME", "")):
        raise ValueError("verify and isolate one Vulkan PCI address before serving")
    if not Path(model).is_file():
        raise FileNotFoundError(model)
    if config["flash"] not in ("on", "off"):
        raise ValueError("flash must be on or off")
    lanes, batch, ubatch = (int(config[k]) for k in ("lanes", "batch", "ubatch"))
    if min(lanes, batch, ubatch, ctx_per_slot) <= 0 or batch < ubatch:
        raise ValueError("invalid context, slot count or batch size")
    with socket.socket() as s:
        s.bind((_LOOPBACK, 0))
        port = s.getsockname()[1]
    alias = "pivot-" + secrets.token_hex(12)
    cmd = [
        str(server),
        "--model",
        str(model),
        "--host",
        _LOOPBACK,
        "--port",
        str(port),
        "--alias",
        alias,
        "--device",
        device,
        "--split-mode",
        "none",
        "--main-gpu",
        "0",
        # v1.1.0 hides loader and layer offload messages at the default verbosity.
        "-lv",
        "4",
        "--gpu-layers",
        "999",
        "--fit",
        "off",
        "--threads",
        "2",
        "--threads-batch",
        "2",
        "--threads-http",
        str(max(16, lanes + 2)),
        "--timeout",
        str(_REQUEST_TIMEOUT),
        "--ctx-size",
        str(lanes * ctx_per_slot),
        "--parallel",
        str(lanes),
        "--batch-size",
        str(batch),
        "--ubatch-size",
        str(ubatch),
        "--flash-attn",
        config["flash"],
        "--cache-ram",
        "0",
        "--no-cache-prompt",
        "--no-webui",
    ]
    # Strip environment aliases that could change server defaults, including
    # RPC, alternate backends, model paths, adapters, HTTP port and logging.
    clean = {k: v for k, v in env.items() if not k.startswith(("LLAMA_ARG_", "LLAMA_LOG_"))}
    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    # Use a fresh log for each launch. Previous successful offload messages
    # must never validate the current process.
    with log.open("ab") as stream:
        stream.truncate(0)
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _EXEC, str(os.getpid()), *cmd],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=clean,
        )
    try:
        try:
            _wait_ready(proc, port, alias)
            _offload(log.read_text(errors="replace"), device)
        except Exception as err:
            detail = log.read_text(errors="replace")[-1500:]
            raise RuntimeError(
                f"{err}; check llama-server version and device binding, inspect {log}\n{detail}"
            ) from err
        yield f"http://{_LOOPBACK}:{port}"
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited unexpectedly ({proc.returncode}), see {log}")
    finally:
        _stop(proc)


def _seed(*parts):
    return (
        int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4], "big") & 0x7FFFFFFF
    )


def _tokens(port):
    # Tokenize a public, synthetic input once per process. No model-specific
    # vocab size assumptions or user prompts enter the measurement trace.
    corpus = " ".join(
        f"Trial {i} measured {2000 + i * 3} requests with depth {i % 9}. "
        f"Compare latency and batching on shard {i % 5} against the previous run."
        for i in range(64)
    )
    ids = _json(port, "/tokenize", json.dumps({"content": corpus, "add_special": False}).encode())[
        "tokens"
    ]
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        raise RuntimeError("expected a token ID array from /tokenize")
    return ids


def _payload(ids, w, seed):
    # IDs, not text: no implicit BOS or tokenizer boundary effects at truncation.
    tokens = random.Random(seed).choices(ids, k=w["prompt"])
    payload = json.dumps(
        dict(
            prompt=tokens,
            n_predict=w["generate"],
            stream=True,
            return_tokens=True,
            return_progress=False,
            seed=seed,
            temperature=0,
            ignore_eos=True,
            cache_prompt=False,
        ),
        separators=(",", ":"),
    ).encode()
    token_hash = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    return payload, token_hash


def _validate(result, w):
    timing = result.get("timings") or {}
    got = (
        result.get("tokens_evaluated"),
        timing.get("prompt_n"),
        result.get("tokens_predicted"),
        timing.get("predicted_n"),
    )
    if (
        got != (w["prompt"], w["prompt"], w["generate"], w["generate"])
        or timing.get("cache_n", 0) != 0
        or result.get("truncated", False)
    ):
        raise RuntimeError(
            f"uncached request count mismatch for {w['name']}: "
            f"prompt/processed/generated/decoded={got}, "
            f"cache_n={timing.get('cache_n')}, truncated={result.get('truncated')}"
        )
    # The timings.cache_n field indicates reused input. The response's
    # tokens_cached can include the new tokens retained after completion.
    for field in ("prompt_ms", "predicted_ms"):
        value = timing.get(field)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise RuntimeError(f"invalid /completion timing {field}={value!r}")
    json.dumps(timing, allow_nan=False)
    return timing


def _read_stream(reply):
    """Parse llama.cpp /completion's single-line JSON SSE records.

    TTFT is reception of the first token event, even if the ID decodes to
    empty text. Ignore headers, pings, and prompt progress. The final event
    owns the token counts, since partial records can coalesce UTF-8 pieces.
    """
    first = None
    for line in reply:
        if not line.startswith(b"data:"):
            continue
        received = time.perf_counter_ns()
        raw = line[5:].strip()
        if raw == b"[DONE]":
            break
        if not raw:
            continue
        event = json.loads(raw)
        if not isinstance(event, dict) or "error" in event:
            raise RuntimeError(f"unexpected completion event {raw[:360]!r}")
        if "prompt_progress" in event:
            continue
        if first is None and (event.get("tokens") or event.get("content")):
            first = received
        if event.get("stop") is True:
            if first is None:
                raise RuntimeError("completion terminated without a first token")
            return first, received, event
    raise RuntimeError("incomplete /completion SSE stream, no terminal timing record")


def _completion(port, body):
    client = http.client.HTTPConnection(_LOOPBACK, port, timeout=_REQUEST_TIMEOUT)
    try:
        client.request(
            "POST",
            "/completion",
            body,
            {
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Connection": "close",
            },
        )
        with client.getresponse() as reply:
            if reply.status != 200:
                raise HttpError("/completion", reply.status, reply.read())
            return _read_stream(reply)
    finally:
        client.close()


def _wave(port, ids, w, rep, seed):
    count = w["concurrency"]
    gate = threading.Barrier(count, timeout=30)
    packets = []
    for index in range(count):
        key = _seed(seed, w["name"], rep, index)
        payload, digest = _payload(ids, w, key)
        packets.append((index, key, payload, digest))

    def request(packet):
        i, key, body, digest = packet
        gate.wait()
        begin = time.perf_counter_ns()
        first_token, end, data = _completion(port, body)
        timing = _validate(data, w)
        return (
            begin,
            end,
            dict(
                client=i,
                seed=key,
                prompt_sha256=digest,
                prompt_tokens=data["tokens_evaluated"],
                generated_tokens=data["tokens_predicted"],
                latency_ms=(end - begin) / 1e6,
                ttft_ms=(first_token - begin) / 1e6,
                slot=data.get("id_slot"),
                timings=timing,
            ),
        )

    pool = ThreadPoolExecutor(max_workers=count)
    try:
        results = list(pool.map(request, packets))
    finally:
        # On interruption exit immediately so the server can be terminated,
        # breaking any remaining in-flight HTTP connections.
        gate.abort()
        pool.shutdown(wait=False, cancel_futures=True)
    first = min(start for start, _, _ in results)
    wall = (max(end for _, end, _ in results) - first) / 1e9
    requests = [dict(req, offset_ms=(start - first) / 1e6) for start, _, req in results]
    return dict(
        workload=w["name"],
        rep=rep,
        throughput=sum(req["generated_tokens"] for req in requests) / wall,
        latency_ms=max(req["latency_ms"] for req in requests),
        ttft_ms=max(req["ttft_ms"] for req in requests),
        wall_s=wall,
        requests=requests,
    )


def measure(
    server: str,
    model: str,
    device: str,
    env: dict,
    config: dict,
    workloads: list[dict],
    repeats: int,
    seed: int,
    log_path: str,
    *,
    cancel=None,
    progress=None,
) -> list[dict]:
    """One warm-up per workload then randomized, blocked repetitions.

    Report worst end-to-end latency and worst client time-to-first-token
    separately, both including queueing. Throughput counts generated tokens
    across the entire burst.
    """
    if repeats < 1 or not workloads or len({w["name"] for w in workloads}) != len(workloads):
        raise ValueError("need positive repeats and distinct workload names")
    for w in workloads:
        if any(type(w[k]) is not int or w[k] < 1 for k in ("prompt", "generate", "concurrency")):
            raise ValueError(f"invalid workload {w}")
    context = max(512, max(w["prompt"] + w["generate"] + 64 for w in workloads))
    ctx_per_slot = ((context + 255) // 256) * 256
    rows = []
    with served(server, model, device, env, config, ctx_per_slot, log_path) as base:
        port = int(base.rsplit(":", 1)[-1])
        ids = _tokens(port)
        for rep in range(-1, repeats):
            order = list(workloads)
            random.Random(_seed(seed, "order", rep)).shuffle(order)
            for pos, w in enumerate(order):
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("Measurement stopped by coordinator")
                try:
                    row = _wave(port, ids, w, rep, seed)
                except Exception as err:
                    raise RuntimeError(
                        f"{config['name']} {w['name']} rep={rep} failed: {err}; inspect {log_path}"
                    ) from err
                if rep >= 0:
                    rows.append(row)
                if progress is not None:
                    progress((rep + 1) * len(order) + pos + 1, (repeats + 1) * len(order))
                with Path(log_path).open("a") as output:
                    output.write(
                        f"pivot completed {w['name']} rep={rep} "
                        f"wall_s={row['wall_s']:.5f} tok/s={row['throughput']:.3f}\n"
                    )
    return rows
