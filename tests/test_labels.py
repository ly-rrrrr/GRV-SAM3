"""Object-level labelling (grv_sam3.labels.annotate) against a fake OpenAI-compatible API (no network)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from fake_revos import make_data
from grv_sam3.labels import annotate as A

CALLS = []


class FakeApi(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CALLS.append(body)
        assert self.headers["Authorization"] == "Bearer test-key"
        if body["model"] == "strict-gw" and body.get("response_format", {}).get("type") == "json_schema":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error":"response_format json_schema not supported"}')
            return
        n_img = sum(c.get("type") == "image_url" for c in body["messages"][1]["content"])
        txt = " ".join(c.get("text", "") for c in body["messages"][1]["content"] if c.get("type") == "text")
        cat = "Puppies" if "dog" in txt or "bark" in txt else "the Boys"
        answer = {"observation": f"{n_img} images", "category": cat, "is_part": False, "confidence": "high"}
        out = {
            "choices": [{"message": {"content": "Sure: " + json.dumps(answer)}}],
            "usage": {"total_tokens": 100 * n_img},
        }
        b = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@pytest.fixture
def api():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_objects_label_export(tmp_path, api, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    root = make_data(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=test-key\n")
    run = tmp_path / "run"
    A.main(["objects", "--data-root", str(root), "--out", str(run / "objects.json")])
    objs = json.loads((run / "objects.json").read_text())
    assert len(objs["objects"]) == 5
    o = {x["obj_key"]: x for x in objs["objects"]}
    assert [h["kind"] for h in o["A/v0/1000"]["hints"]] == ["reasoning", "referring"]
    assert not any(h["group"] for h in o["A/v0/1000"]["hints"])
    assert o["B/v1/9999"]["hints"] == [
        {"kind": "referring", "exp_id": "99", "exp": "the group", "group": True}
    ]

    common = [
        "--data-root",
        str(root),
        "--objects",
        str(run / "objects.json"),
        "--api-base",
        api,
        "--env-file",
        str(tmp_path / ".env"),
    ]
    for m in ("model-a", "strict-gw"):
        A.main(
            [
                "label",
                "--model",
                m,
                "--out",
                str(run / f"labels_{m}.jsonl"),
                "--views-dir",
                str(run / "views"),
                "--n-full",
                "6",
                "--n-crop",
                "2",
                "--workers",
                "2",
                "--retries",
                "1",
            ]
            + common
        )
    la = A.read_jsonl(run / "labels_model-a.jsonl")
    assert all(r["status"] == "ok" for r in la)
    assert {r["obj_key"]: r["category"] for r in la}[
        "B/v1/9999"
    ] == "person"  # normalized: "the Boys" -> person
    assert {r["category"] for r in la if r["obj_key"] != "B/v1/9999"} == {"puppy"}
    assert all(r["status"] == "ok" for r in A.read_jsonl(run / "labels_strict-gw.jsonl"))
    imgs = [sum(c.get("type") == "image_url" for c in b["messages"][1]["content"]) for b in CALLS]
    assert max(imgs) == 8 and min(imgs) >= 3
    assert any(
        b.get("response_format", {}).get("type") == "json_object" for b in CALLS if b["model"] == "strict-gw"
    )
    assert "test-key" not in (run / "labels_model-a.jsonl").read_text()
    assert len(list((run / "views").glob("*/*.jpg"))) >= 5 * 3
    assert CALLS[0]["messages"][1]["content"][0]["text"].startswith("Annotator expressions")

    n = len(CALLS)  # resume: nothing left to label
    A.main(["label", "--model", "model-a", "--out", str(run / "labels_model-a.jsonl")] + common)
    assert len(CALLS) == n

    A.main(
        [
            "export",
            "--data-root",
            str(root),
            "--objects",
            str(run / "objects.json"),
            "--labels",
            str(run / "labels_model-a.jsonl"),
            "--out",
            str(run / "revos_labels.json"),
        ]
    )
    ex = json.loads((run / "revos_labels.json").read_text())
    rec = {(r["video_id"], r["exp_id"]): r for r in ex["records"]}
    first = rec[("A/v0", 0)]
    assert (
        first["category"] == "puppy"
        and first["source"] == "object_level:model-a"
        and first["expression"] == "the dog 0"
    )
    assert {"video_id", "exp_id", "expression", "category", "anno_id", "type_id"} <= set(first)
    assert ("A/v0", 7) not in rec, "type 2 (no referent) is not exported"
    assert ("A/v0", 6) in rec or ex["summary"]["expressions"].get("mixed_multi_target")
