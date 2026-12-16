"""Optional human preferences. Run python -m pivot.labels runs/<id> --minutes 30."""

from __future__ import annotations

import argparse
import math
import re
import select
import sys
from pathlib import Path
from time import monotonic

from .common import digest, lock, rows, seed, write_rows
from .critic import _prompts


def _questions(cases):
    """Project the public training questions, independent of outcomes and model votes."""
    questions, seen = {}, set()
    for case in cases:
        cid = case["case_id"]
        if not isinstance(cid, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,160}", cid):
            raise ValueError("Invalid case ID in cases.jsonl")
        if cid in seen:
            raise ValueError("Duplicate case ID in cases.jsonl")
        seen.add(cid)
        if case["split"] != "train" or case["kind"] != "neutral":
            continue
        prompt, pair = case["prompt"], case["pair"]
        # The same blinded comparison as the critic. Each human sees just
        # one order. Both side assignment and presentation order survive resume.
        order = 1 + seed("human-side", cid) % 2
        _, text, letters = _prompts(prompt, pair)[order]
        question = text.rsplit("\n", 1)[0]  # omit the model-only output instruction
        fields = dict(
            case_id=cid,
            sides=dict(zip("XY", letters)),
            question_hash=digest(["human-v1", cid, prompt, pair, question]),
        )
        questions[cid] = question, fields
    return questions


def _read(path: Path, questions: dict) -> list[dict]:
    if not path.exists():
        return []
    answers, seen, elapsed = [], set(), 0.0
    for i, row in enumerate(rows(path), 1):
        where = f"human.jsonl line {i}"
        cid = row.get("case_id") if isinstance(row, dict) else None
        if not isinstance(cid, str) or cid not in questions:
            raise ValueError(f"{where} does not match a neutral training case")
        if cid in seen:
            raise ValueError(f"{where} repeats a case")
        seen.add(cid)
        _, expected = questions[cid]
        if set(row) != set(expected) | {"winner", "seconds", "budget_seconds"} or any(
            row[k] != v for k, v in expected.items()
        ):
            raise ValueError(f"{where} has changed question text, pair, sides or fields")
        if row["winner"] is not None and row["winner"] not in expected["sides"].values():
            raise ValueError(f"{where} has an invalid winner")
        seconds, budget = row["seconds"], row["budget_seconds"]
        if (
            any(type(v) not in (int, float) or not math.isfinite(v) for v in (seconds, budget))
            or seconds < 0
            or budget <= 0
            or elapsed + seconds > budget + 1e-6
        ):
            raise ValueError(f"{where} has invalid timing or exceeds the recorded time budget")
        elapsed += seconds
        answers.append(row)
    return answers


def load_labels(rd: Path, cases: list[dict]) -> dict[str, str | None]:
    """Read validated original-letter preferences. A saved tie has value None."""
    path = rd / "human.jsonl"
    if not path.exists():
        return {}
    return {r["case_id"]: r["winner"] for r in _read(path, _questions(cases))}


def _ask(deadline: float) -> str | None:
    while True:
        remaining = deadline - monotonic()
        if remaining <= 0:
            return None
        print("X or Y to choose, T for a tie, Q to save and quit > ", end="", flush=True)
        if sys.stdin.isatty() and not select.select([sys.stdin], [], [], remaining)[0]:
            return None
        try:
            answer = input().strip().upper()
        except (EOFError, KeyboardInterrupt):
            return "Q"
        if answer in {"X", "Y", "T", "Q"}:
            return answer
        print("Please enter one of the four keys.")


def collect(rd: Path, minutes: float) -> None:
    budget = minutes * 60.0
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("--minutes must be positive and finite")
    if not (rd / "cases.jsonl").is_file():
        raise ValueError("Run directory needs cases.jsonl. Prepare the cases first.")
    with lock(rd / ".human.lock"):
        if (rd / "fits/human/labels.json").exists():
            raise ValueError(
                "Training used these frozen labels. Start a fresh tagged run to change them."
            )
        path = rd / "human.jsonl"
        questions = _questions(rows(rd / "cases.jsonl"))
        answers = _read(path, questions)
        spent = sum(r["seconds"] for r in answers)
        done = {r["case_id"] for r in answers}
        # Shuffle across GPU/workload blocks without using hidden fields.
        todo = sorted(questions.keys() - done, key=lambda cid: digest(["human-order", cid]))
        print(f"Training comparisons · {len(done)} of {len(questions)} answered")
        print(
            "Choose which action you would take given the evidence shown. "
            "Each answer is saved immediately. Ties are excluded from training."
        )
        for cid in todo:
            left = budget - spent
            if left <= 0:
                print("Time budget used. Increase --minutes to continue.")
                break
            question, fields = questions[cid]
            print(f"\n[{len(answers) + 1}/{len(questions)}] {left / 60:.1f} min left")
            start = monotonic()
            print(question)
            key = _ask(start + left)
            seconds = monotonic() - start
            if key == "Q":
                break
            if key is None or seconds > left:
                print("\nTime expired. The last question remains unanswered.")
                break
            answers.append(
                dict(fields, winner=fields["sides"].get(key), seconds=seconds, budget_seconds=budget)
            )
            # Atomic replacement keeps Ctrl-C or a killed process from leaving
            # a partial last JSON object. Store only validated, structured data.
            write_rows(path, answers)
            spent += seconds
        ties = sum(r["winner"] is None for r in answers)
        print(
            f"\nSaved preferences: {len(answers) - ties}   Ties: {ties}   "
            f"Recorded decision time: {spent:.1f} s"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Collect anonymous PIVOT training preferences.")
    parser.add_argument("run", type=Path, help="Run directory containing cases.jsonl")
    parser.add_argument(
        "--minutes",
        type=float,
        default=30,
        help="Total time for saved decisions across restarts (default 30). "
        "Increase the value to extend an existing run.",
    )
    args = parser.parse_args(argv)
    try:
        collect(args.run, args.minutes)
    except (OSError, RuntimeError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        print("\nStopped. Rerun to resume at the first unanswered comparison.")


if __name__ == "__main__":
    main()
