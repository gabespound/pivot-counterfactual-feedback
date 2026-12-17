"""Three independent, constrained Qwen2.5 judgments per incident.

Inputs end with six single-line actions ("A. ...", ..., "F. ...") and a
one-line answer instruction. Keep the preceding task description independent
of labels. Pairwise votes are returned as original letters, never positions.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from http.client import HTTPException
from itertools import islice

from .bench import HttpError, _json

_ACTIONS = "ABCDEF"
_ATTEMPTS = 3
_TRANSIENT = {408, 429, 500, 502, 503, 504}
# Match the GGUF's corresponding HF tokenizer.apply_chat_template for one
# user message with add_generation_prompt=True, including Qwen's system turn.
_CHAT = (
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. "
    "You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    "{}<|im_end|>\n<|im_start|>assistant\n"
)


def _prompts(prompt: str, pair: list[str]) -> list[tuple[str, str, str]]:
    """Build each user message and the position-to-original-letter map."""
    if (
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or not all(isinstance(a, str) and len(a) == 1 and a in _ACTIONS for a in pair)
        or pair[0] == pair[1]
    ):
        raise ValueError("pair must contain two different actions from A through F")
    if not isinstance(prompt, str) or "<|im_" in prompt or "<|endoftext|>" in prompt:
        raise ValueError("expected user text without ChatML control tokens")
    lines = [line.strip() for line in prompt.splitlines() if line.strip()]
    options = {}
    for line in lines[-7:-1]:
        match = re.fullmatch(r"([A-F])[.):]\s+(.+)", line)
        if match:
            options[match[1]] = match[2]
    if len(options) != 6:
        raise ValueError(
            "expected six distinct action lines A. ... through F. ... "
            "followed by a one-line answer instruction"
        )
    # Do not include the original lettered options or any other record fields
    # in a paired prompt. X and Y cannot be confused with configurations 1
    # and 2 mentioned in the task. Only the order of the two texts changes.
    prefix = "\n".join(lines[:-7])
    result = [("choice", prompt, _ACTIONS)]
    for name, (first, second) in (("pair_ab", pair), ("pair_ba", pair[::-1])):
        user = f"{prefix}\nX. {options[first]}\nY. {options[second]}\nReturn one letter only."
        result.append((name, user, first + second))
    return result


def _complete(port: int, user: str, labels: str, seed: int) -> tuple[int, dict]:
    payload = json.dumps(
        dict(
            prompt=_CHAT.format(user),
            grammar=f"root ::= [{labels}]",
            temperature=0,
            seed=seed,
            n_predict=1,
            cache_prompt=False,
            stream=False,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            repeat_penalty=1.0,
        )
    ).encode()
    start = time.monotonic()
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            reply = _json(port, "/completion", payload, timeout=120)
            break
        except (HTTPException, OSError, HttpError, json.JSONDecodeError) as exc:
            if isinstance(exc, HttpError) and exc.status not in _TRANSIENT:
                raise
            if attempt == _ATTEMPTS:
                raise RuntimeError(f"failed after {attempt} attempts: {exc}") from exc
            time.sleep(0.25 * 2 ** (attempt - 1))
    if reply.get("truncated"):
        raise RuntimeError("truncated critic prompt, increase context per slot")
    token = reply.get("content")
    if not isinstance(token, str) or len(token) != 1 or token not in labels:
        raise RuntimeError(f"expected one of {labels}, received {token!r}")
    timing = {
        "wall_ms": round((time.monotonic() - start) * 1000, 3),
        "attempts": attempt,
        "prompt_n": reply.get("tokens_evaluated"),
    }
    return labels.index(token), timing


def judge(base_url: str, record: dict) -> dict:
    """Return the direct six-way vote and both blind pairwise votes."""
    endpoint = re.fullmatch(r"http://127\.0\.0\.1:(\d{1,5})/?", base_url)
    if not endpoint or not 1 <= int(endpoint[1]) <= 65535:
        raise ValueError("expected a private loopback URL from bench.served()")
    seed = record["seed"]
    if type(seed) is not int or not 0 <= seed < 0xFFFFFFFF:
        raise ValueError("expected a deterministic uint32 seed (excluding 0xffffffff)")
    votes = {"case_id": record["case_id"], "timing": {}}
    for name, user, actions in _prompts(record["prompt"], record["pair"]):
        labels = _ACTIONS if name == "choice" else "XY"
        try:
            index, timing = _complete(int(endpoint[1]), user, labels, seed)
        except RuntimeError as exc:
            raise RuntimeError(f"{record['case_id']} {name}: {exc}") from exc
        votes[name] = actions[index]
        votes["timing"][name] = timing
    # Never use the six-way vote to break a positional disagreement.
    ab, ba = votes["pair_ab"], votes["pair_ba"]
    votes["consensus"] = ab if ab == ba else None
    return votes


def run_queue(base_url: str, records: list[dict], lanes: int) -> Iterator[dict]:
    """Yield complete records as they finish, with at most one request per lane."""
    if type(lanes) is not int or lanes < 1:
        raise ValueError("lanes must be a positive integer")
    remaining = iter(records)
    with ThreadPoolExecutor(max_workers=lanes, thread_name_prefix="critic") as pool:
        pending = {pool.submit(judge, base_url, r) for r in islice(remaining, lanes)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                for record in islice(remaining, 1):
                    pending.add(pool.submit(judge, base_url, record))
