import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pivot import labels
from pivot.common import rows, write_rows


def case(cid="abc", **overrides):
    result = dict(
        case_id=cid,
        split="train",
        kind="neutral",
        prompt=(
            "Choose one action.\nAvailable decisions:\n"
            "A. Deploy option 1.\nB. Omitted choice B.\nC. Omitted choice C.\n"
            "D. Keep the baseline.\nE. Omitted choice E.\nF. Omitted choice F.\n"
            "Return one letter only."
        ),
        pair=["D", "A"],
        worlds="hidden-score",
        expected="hidden-reward",
    )
    return dict(result, **overrides)


class LabelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.rd = Path(tmp.name)
        self.path = self.rd / "human.jsonl"
        self.cases = [
            case("secret-case"),
            case("second-case"),
            case("hint", kind="hint", prompt="secret-hint"),
            case("test", split="test", prompt="secret-test"),
            case("transfer", split="transfer", prompt="secret-transfer"),
        ]
        write_rows(self.rd / "cases.jsonl", self.cases)

    def run_cli(self, keys, minutes="30"):
        out = StringIO()
        with patch("sys.stdin", StringIO("".join(f"{key}\n" for key in keys))), redirect_stdout(out):
            labels.main([str(self.rd), "--minutes", minutes])
        return out.getvalue()

    def test_cli_blind_filter_resume_and_ties(self):
        self.assertEqual(labels.load_labels(self.rd, self.cases), {})
        display = self.run_cli(["arbitrary-feedback", "x", "Q"])
        self.assertIn("Choose one action.", display)
        self.assertIn("Keep the baseline.", display)
        self.assertIn("Deploy option 1.", display)
        self.assertIn("X. ", display)
        self.assertIn("Y. ", display)
        for secret in (
            "secret-",
            "hidden-",
            "Omitted",
            "A. Deploy",
            "D. Keep",
            "arbitrary-feedback",
            "Return one letter only.",
        ):
            self.assertNotIn(secret, display)
        (first,) = rows(self.path)
        self.assertEqual(first["winner"], first["sides"]["X"])
        self.assertEqual(set(first["sides"].values()), {"A", "D"})
        self.assertEqual(first["budget_seconds"], 1800)
        self.assertGreaterEqual(first["seconds"], 0)
        self.assertEqual(len(first["question_hash"]), 64)
        self.assertEqual(
            set(first), {"case_id", "winner", "sides", "seconds", "question_hash", "budget_seconds"}
        )
        for secret in ("Choose one", "hidden-", "Deploy", "arbitrary-feedback"):
            self.assertNotIn(secret, self.path.read_text())
        output = self.run_cli(["T"])
        self.assertEqual(output.count("Choose one action."), 1)
        original, second = rows(self.path)
        self.assertEqual(first, original)
        self.assertIsNone(second["winner"])
        self.assertNotIn("Choose one action.", self.run_cli(["Y"]))
        self.assertEqual(
            labels.load_labels(self.rd, self.cases),
            {first["case_id"]: first["winner"], second["case_id"]: None},
        )

    def test_stale_case_and_invalid_records(self):
        self.run_cli(["Y"])
        (answer,) = rows(self.path)
        self.assertEqual(answer["winner"], answer["sides"]["Y"])
        cid = answer["case_id"]
        for change in (
            dict(prompt=case()["prompt"].replace("option 1", "option 2")),
            dict(pair=["A", "D"]),
            dict(kind="hint"),
            dict(split="test"),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                labels.load_labels(self.rd, [case(cid, **change)])
        for bad in (
            dict(case_id="test"),
            dict(case_id="transfer"),
            dict(case_id="hint"),
            dict(winner="C"),
            dict(seconds=-1),
            dict(budget_seconds=0),
            dict(seconds=1900),
            dict(note="free text"),
            dict(sides={"X": "D"}),
        ):
            write_rows(self.path, [dict(answer, **bad)])
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                labels.load_labels(self.rd, self.cases)
        write_rows(self.path, [answer, answer])
        with self.assertRaisesRegex(ValueError, "repeats"):
            labels.load_labels(self.rd, self.cases)

    def test_budget_resume_early_exit_and_late_answer(self):
        self.run_cli([])  # EOF without a vote
        self.assertFalse(self.path.exists())
        with patch.object(labels, "monotonic", side_effect=[10, 10, 71]):
            out = self.run_cli(["X"], "1")
        self.assertIn("Time expired", out)
        self.assertFalse(self.path.exists())
        with patch.object(labels, "monotonic", side_effect=[10, 10, 70]):
            self.run_cli(["Y"], "1")
        self.assertEqual(len(list(rows(self.path))), 1)
        self.assertNotIn("Choose one action.", self.run_cli(["X"], "1"))
        self.run_cli(["X"], "2")
        self.assertEqual([r["budget_seconds"] for r in rows(self.path)], [60, 120])
        for invalid in (-1, 0, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                labels.collect(self.rd, invalid)

    def test_terminal_times_out_without_blocking(self):
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("pivot.labels.select.select", return_value=([], [], [])),
            patch("builtins.input") as user_input,
            redirect_stdout(StringIO()),
        ):
            labels.collect(self.rd, 0.01)
            user_input.assert_not_called()
        self.assertFalse(self.path.exists())


if __name__ == "__main__":
    unittest.main()
