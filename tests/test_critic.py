import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from pivot import critic

BASE = "http://127.0.0.1:9000"
RECORD = {
    "case_id": "private-case",
    "seed": 317,
    "pair": ["D", "A"],
    "prompt": (
        "Select a decision.\nAvailable decisions:\n"
        "A. Deploy option 2.\nB. Keep the baseline.\nC. Try a probe.\n"
        "D. Deploy option 1.\nE. Ask about latency.\nF. Gather traces.\n"
        "Return one letter only."
    ),
}


class CriticTests(unittest.TestCase):
    def test_private_server_blinded_pair_and_transient_retry(self):
        calls = []
        responses = iter([(200, "F"), (503, ""), (200, "X"), (200, "Y")])

        class Fake(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, body))
                status, label = next(responses)
                data = json.dumps({"content": label, "tokens_evaluated": 76}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with ThreadingHTTPServer(("127.0.0.1", 0), Fake) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.01,))
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}"
                result = critic.judge(url, dict(RECORD, audit="hidden-data"))
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(result["case_id"], RECORD["case_id"])
        self.assertEqual(result["choice"], "F")
        for field in ("pair_ab", "pair_ba", "consensus"):
            self.assertEqual(result[field], "D")
        self.assertEqual(result["timing"]["pair_ab"]["attempts"], 2)
        self.assertEqual(result["timing"]["pair_ba"]["prompt_n"], 76)
        self.assertEqual(calls[1], calls[2])
        for index, (path, body) in enumerate(calls):
            self.assertEqual(path, "/completion")
            self.assertEqual(body["seed"], 317)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["n_predict"], 1)
            self.assertFalse(body["cache_prompt"])
            self.assertFalse(body["stream"])
            self.assertEqual(body["grammar"], "root ::= [XY]" if index else "root ::= [ABCDEF]")
            prompt = body["prompt"]
            self.assertNotIn("hidden-data", prompt)
            self.assertNotIn("private-case", prompt)
            self.assertIn("<|im_start|>user\nSelect a decision.", prompt)
            self.assertTrue(prompt.endswith("<|im_end|>\n<|im_start|>assistant\n"))
            if index == 0:
                self.assertIn(RECORD["prompt"], prompt)
            else:
                self.assertNotIn("Keep the baseline.", prompt)
                self.assertNotRegex(prompt, r"\n[A-F]\. ")
                first, second = (2, 1) if index == 3 else (1, 2)
                self.assertIn(f"X. Deploy option {first}.\nY. Deploy option {second}.", prompt)

    def test_first_position_bias_does_not_become_a_preference(self):
        with patch.object(critic, "_json", side_effect=[{"content": t} for t in "DXX"]):
            result = critic.judge(BASE, RECORD)
        self.assertEqual(result["pair_ab"], "D")
        self.assertEqual(result["pair_ba"], "A")
        self.assertIsNone(result["consensus"])

    def test_incomplete_or_illegal_votes_fail(self):
        for bad in (
            {"content": "A", "truncated": True},
            {"content": "Z"},
            {"content": "AB"},
            {"content": ""},
            {},
        ):
            with self.subTest(bad=bad), patch.object(critic, "_json", return_value=bad) as post:
                with self.assertRaisesRegex(RuntimeError, "private-case choice"):
                    critic.judge(BASE, RECORD)
                self.assertEqual(post.call_count, 1)
        with patch.object(critic, "_json", side_effect=[{"content": "A"}, {"content": "A"}]):
            with self.assertRaisesRegex(RuntimeError, "private-case pair_ab"):
                critic.judge(BASE, RECORD)

    def test_permanent_http_failure_and_retry_limit(self):
        for error, attempts in [
            (critic.HttpError("/completion", 400, b"bad grammar"), 1),
            (TimeoutError(), 3),
        ]:
            with (
                patch.object(critic, "_json", side_effect=error) as post,
                patch.object(critic.time, "sleep"),
            ):
                with self.assertRaisesRegex(RuntimeError, "private-case choice"):
                    critic.judge(BASE, RECORD)
                self.assertEqual(post.call_count, attempts)

    def test_bad_inputs_are_rejected_before_requests(self):
        with patch.object(critic, "_json") as post:
            for delta in (
                dict(pair=["A", "A"]),
                dict(pair=["B", "G"]),
                dict(seed=-1),
                dict(prompt=RECORD["prompt"].replace("B.", "C.")),
            ):
                with self.assertRaises(ValueError):
                    critic.judge(BASE, dict(RECORD, **delta))
            with self.assertRaises(ValueError):
                critic.judge("http://remote.invalid:9000", RECORD)
            post.assert_not_called()

    def test_stream_is_bounded_and_not_blocked_by_slow_first_record(self):
        consumed = []
        release = threading.Event()

        def source():
            for i in range(10):
                consumed.append(i)
                yield {"case_id": i}

        def fake_judge(base_url, record):
            if record["case_id"] == 0:
                self.assertTrue(release.wait(3))
            return record

        with patch.object(critic, "judge", side_effect=fake_judge):
            stream = critic.run_queue(BASE, source(), lanes=2)
            try:
                first = next(stream)
                self.assertEqual(first["case_id"], 1)
                self.assertEqual(consumed, [0, 1])
            finally:
                release.set()
            results = [first, *stream]
            self.assertEqual(sorted(r["case_id"] for r in results), list(range(10)))
        self.assertEqual(list(critic.run_queue(BASE, [], lanes=1)), [])
        with self.assertRaises(ValueError):
            list(critic.run_queue(BASE, [], lanes=0))


if __name__ == "__main__":
    unittest.main()
