"""CPU robustness test of the label step against a misbehaving fake API:
flaky 503/429 (retried), killed process mid-run (resume, no object paid twice), broken last line, 402 (stops at once).
"""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fake_revos import make_data
from grv_sam3.labels import annotate as A

ROOT = Path(__file__).resolve().parents[1]

MODE = {"m": "flaky"}
SEEN = Counter()
OKS = Counter()
LOCK = threading.Lock()


class Api(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj, headers=()):
        b = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        key = hash(json.dumps(body["messages"][1]["content"]))  # one object = one distinct request content
        with LOCK:
            SEEN[key] += 1
            n = SEEN[key]
        if MODE["m"] == "nobalance":
            return self._send(402, {"error": {"message": "insufficient balance"}})
        if MODE["m"] == "flaky" and n == 1:
            return self._send(503, {"error": "upstream overloaded"})
        if MODE["m"] == "flaky" and n == 2:
            return self._send(429, {"error": "rate limited"}, [("Retry-After", "0")])
        if MODE["m"] == "slow":
            time.sleep(0.4)
        with LOCK:
            OKS[key] += 1
        self._send(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "observation": "x",
                                    "category": "dog",
                                    "is_part": False,
                                    "confidence": "high",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 20},
            },
        )


def test_retries_resume_and_fatal_errors(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    tmp = tmp_path
    root = make_data(tmp, n_videos=12)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/v1"
    (tmp / ".env").write_text("OPENAI_API_KEY=test-key\n")
    objs = tmp / "objects.json"
    A.main(["objects", "--data-root", str(root), "--out", str(objs)])
    n_obj = len(json.loads(objs.read_text())["objects"])
    common = [
        "--data-root",
        str(root),
        "--objects",
        str(objs),
        "--api-base",
        base,
        "--env-file",
        str(tmp / ".env"),
        "--workers",
        "3",
    ]

    # 1) flaky gateway: every object gets 503 then 429 first, must still end ok
    out1 = tmp / "labels_flaky.jsonl"
    A.main(["label", "--model", "m", "--out", str(out1), "--retries", "3"] + common)
    r1 = A.read_jsonl(out1)
    assert len(r1) == n_obj and all(r["status"] == "ok" for r in r1), Counter(r["status"] for r in r1)
    print("[robust] flaky 503/429 -> all ok")

    # 2) kill mid-run (SIGINT), corrupt last line, resume: every object labelled, none paid twice
    MODE["m"] = "slow"
    SEEN.clear()
    OKS.clear()
    out2 = tmp / "labels_kill.jsonl"
    cmd = [
        sys.executable,
        "-m",
        "grv_sam3.labels.annotate",
        "label",
        "--model",
        "m",
        "--out",
        str(out2),
    ] + common
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(2.0)
    p.send_signal(signal.SIGINT)
    t0 = time.time()
    outp, _ = p.communicate(timeout=30)
    assert time.time() - t0 < 5, "Ctrl-C must stop quickly"
    assert "stopped" in outp, outp[-500:]
    part = A.read_jsonl(out2)
    assert 0 < len(part) < n_obj, len(part)
    with open(out2, "a") as f:
        f.write('{"obj_key": "broken')  # simulate a half-written line
    MODE["m"] = "ok"
    A.main(["label", "--model", "m", "--out", str(out2)] + common)
    r2 = A.read_jsonl(out2)
    ok = [r["obj_key"] for r in r2 if r["status"] == "ok"]
    assert len(set(ok)) == n_obj and len(ok) == n_obj, (len(ok), len(set(ok)), n_obj)
    assert max(OKS.values()) == 1, "an object was paid twice"
    print(f"[robust] SIGINT after {len(part)}/{n_obj}, broken line, resume -> {n_obj}/{n_obj}, no duplicates")

    # 3) no balance: stop at once instead of burning retries on every object
    MODE["m"] = "nobalance"
    SEEN.clear()
    out3 = tmp / "labels_402.jsonl"
    t0 = time.time()
    A.main(["label", "--model", "m", "--out", str(out3)] + common)
    assert time.time() - t0 < 10 and sum(SEEN.values()) <= 6, (time.time() - t0, sum(SEEN.values()))
    print(f"[robust] 402 -> stopped after {sum(SEEN.values())} calls")

    # 4) export still reads files with broken lines
    A.main(
        [
            "export",
            "--data-root",
            str(root),
            "--objects",
            str(objs),
            "--labels",
            str(out2),
            "--out",
            str(tmp / "x.json"),
        ]
    )
    srv.shutdown()
