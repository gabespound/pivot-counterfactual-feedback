"""Loopback integration tests. Uses a disposable stdlib HTTP child, no weights."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pivot import bench

SERVER = r"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os, sys, json, time

def arg(k):
    return sys.argv[sys.argv.index(k)+1]
mode=os.environ.get('TEST_MODE')
Path(os.environ['TEST_PID']).write_text(str(os.getpid()))
assert 'LLAMA_ARG_RPC' not in os.environ
assert arg('--host')=='127.0.0.1' and arg('--split-mode')=='none'
assert arg('-lv')=='4'
assert arg('--cache-ram')=='0' and '--no-cache-prompt' in sys.argv
assert arg('--ctx-size') == os.environ['TEST_CTX']
if mode=='exit':
    sys.exit('fake server startup error')
print('load_tensors: %s model buffer size = 780 MiB' % arg('--device'),flush=True)
print('load_tensors: offloaded %d/28 layers to GPU' % (27 if mode=='partial' else 28),flush=True)
class Handler(BaseHTTPRequestHandler):
    def send_json(self,obj):
        raw=json.dumps(obj).encode()
        self.send_response(200)
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path=='/health':
            return self.send_json({'status':'ok'})
        assert self.path=='/v1/models'
        self.send_json({'data':[{'id':'wrong' if mode=='wrong' else arg('--alias')}]})
    def do_POST(self):
        data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path=='/tokenize':
            return self.send_json({'tokens':list(range(1,80))})
        assert self.path=='/completion'
        assert data['ignore_eos'] and not data['cache_prompt'] and data['stream'] and data['return_tokens']
        assert all(isinstance(x,int) for x in data['prompt'])
        time.sleep(0.006)
        p=len(data['prompt'])
        n=data['n_predict']
        t={'prompt_n':p,'predicted_n':n,'cache_n':int(mode=='cached'),
           'prompt_ms':1,'predicted_ms':4}
        self.send_response(200)
        self.send_header('Content-Type','text/event-stream')
        self.send_header('Transfer-Encoding','chunked')
        self.end_headers()
        def emit(chunk):
            self.wfile.write(b'%X\r\n'%len(chunk)+chunk+b'\r\n')
            self.wfile.flush()
        emit(b': ping\n\ndata: {"prompt_progress":{},"tokens":[0]}\n\n')
        for i in range(n):
            emit(b'data: '+json.dumps(dict(tokens=[i+1], stop=False, content='')).encode()+b'\n\n')
            time.sleep(0.001)
        emit(b'data: '+json.dumps({'tokens_evaluated':p,'tokens_predicted':n,
             'tokens_cached':p+n-1,'timings':t,'id_slot':0,'truncated':False,
             'stop':True,'tokens':[],'content':''}).encode()+b'\n\n')
        emit(b'')
ThreadingHTTPServer((arg('--host'),int(arg('--port'))),Handler).serve_forever()
"""


class Bench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.server = root / "fake-server"
        self.server.write_text(f"#!{sys.executable}\n" + SERVER)
        self.server.chmod(0o700)
        self.weights = root / "dummy.gguf"
        self.weights.touch()
        self.pid = root / "pid"
        self.log = root / "sub" / "server.log"
        self.env = dict(
            os.environ,
            TEST_PID=str(self.pid),
            TEST_CTX="1024",
            LLAMA_ARG_RPC="forbidden",
            DRI_PRIME="pci-0000_e8_00_0!",
        )
        self.cfg = dict(name="small", batch=256, ubatch=128, lanes=2, flash="off")
        self.w = [
            dict(name="a", prompt=33, generate=8, concurrency=3),
            dict(name="b", prompt=61, generate=15, concurrency=1),
        ]
        self.args = [str(self.server), str(self.weights), "Vulkan0", self.env, self.cfg]

    def assert_stopped(self):
        with self.assertRaises(ProcessLookupError):
            os.kill(int(self.pid.read_text()), 0)

    def test_measure_and_replay(self):
        rows = bench.measure(*self.args, self.w, 2, 7, self.log)
        self.assert_stopped()
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            {(r["workload"], r["rep"]) for r in rows}, {("a", 0), ("b", 0), ("a", 1), ("b", 1)}
        )
        for row in rows:
            w = next(w for w in self.w if w["name"] == row["workload"])
            requests = row["requests"]
            self.assertEqual(len(requests), w["concurrency"])
            self.assertAlmostEqual(row["throughput"] * row["wall_s"], w["concurrency"] * w["generate"])
            self.assertEqual(row["latency_ms"], max(r["latency_ms"] for r in requests))
            self.assertEqual(row["ttft_ms"], max(r["ttft_ms"] for r in requests))
            self.assertTrue(all(0 < r["ttft_ms"] < r["latency_ms"] for r in requests))
            self.assertAlmostEqual(
                row["wall_s"] * 1000, max(r["offset_ms"] + r["latency_ms"] for r in requests)
            )
            self.assertTrue(all(r["timings"]["prompt_n"] == w["prompt"] for r in requests))
        log = self.log.read_text()
        self.assertEqual(log.count("rep=-1"), 2)
        self.assertEqual(log.count("POST /completion"), 12)
        hashes = [r["prompt_sha256"] for row in rows for r in row["requests"]]
        self.assertEqual(len(set(hashes)), 8)
        self.cfg.update(batch=512, flash="on")
        other = bench.measure(*self.args, self.w, 2, 7, self.log)
        self.assertEqual(hashes, [r["prompt_sha256"] for row in other for r in row["requests"]])
        self.assert_stopped()

    def test_cancel_and_report_between_waves(self):
        import threading
        stop = threading.Event()
        updates = []

        def update(done, total):
            updates.append((done, total))
            stop.set()

        with self.assertRaisesRegex(InterruptedError, "stopped by coordinator"):
            bench.measure(*self.args, self.w, 2, 7, self.log, cancel=stop, progress=update)
        self.assertEqual(updates, [(1, 6)])
        self.assert_stopped()

    def test_reclaim_child_on_interrupt(self):
        with self.assertRaises(KeyboardInterrupt):
            with bench.served(*self.args, 512, self.log) as url:
                self.assertTrue(url.startswith("http://127.0.0.1:"))
                raise KeyboardInterrupt()
        self.assert_stopped()

    def test_bad_startup_or_reused_prompt(self):
        for mode, reason in [
            ("partial", "full layer"),
            ("wrong", "alias mismatch"),
            ("cached", "uncached request"),
            ("exit", "fake server startup error"),
        ]:
            with self.subTest(mode=mode), self.assertRaisesRegex(RuntimeError, reason):
                self.env["TEST_MODE"] = mode
                bench.measure(*self.args, self.w, 1, 42, self.log)
            self.assert_stopped()

    def test_fail_before_launch_if_unisolated(self):
        self.env.pop("DRI_PRIME")
        with self.assertRaises(ValueError):
            bench.measure(*self.args, self.w, 1, 0, self.log)
        self.assertFalse(self.pid.exists())

    def test_sse_ignores_pings_and_requires_final_record(self):
        lines = [
            b": keepalive",
            b"",
            b'data: {"prompt_progress":{},"tokens":[0]}',
            b'data: {"tokens":[],"content":""}',
            b'data: {"tokens":[5],"content":""}',
            b'data: {"stop":true,"tokens":[]}',
            b"data: [DONE]",
        ]
        with patch("pivot.bench.time.perf_counter_ns", side_effect=[10, 20, 30, 40]):
            first, end, result = bench._read_stream(lines)
        self.assertEqual((first, end), (30, 40))
        self.assertTrue(result["stop"])
        for stream in (lines[:5], lines[5:], [b"data: [DONE]"], [b'data: {"error":{}}']):
            with self.assertRaises(RuntimeError):
                bench._read_stream(stream)

    def test_counts_and_timings(self):
        valid = dict(
            tokens_evaluated=33,
            tokens_predicted=8,
            timings=dict(prompt_n=33, predicted_n=8, prompt_ms=2, predicted_ms=5),
        )
        bench._validate(valid, self.w[0])
        for mutation in [
            dict(tokens_predicted=7),
            dict(truncated=True),
            dict(timings=dict(valid["timings"], prompt_n=32)),
            dict(timings=dict(valid["timings"], predicted_ms=float("nan"))),
        ]:
            with self.assertRaises(RuntimeError):
                bench._validate(dict(valid, **mutation), self.w[0])


if __name__ == "__main__":
    unittest.main()
