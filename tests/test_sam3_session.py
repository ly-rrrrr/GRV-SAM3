"""SAM3Session.track_seed falls back to a text-warmed session when the tracker refuses a point prompt
before any propagation (unpatched SAM3)."""

import numpy as np

from grv_sam3.recall import sam3_session


class FakePredictor:
    """Point prompts need a prior propagation; text objects get id 0, a point object its obj_id."""

    model = object()

    def __init__(self):
        self.log, self.cached, self.objs = [], False, []

    def handle_request(self, r):
        self.log.append(r["type"] + ("/text" if "text" in r else "/points" if "points" in r else ""))
        if r["type"] == "start_session":
            return {"session_id": "s"}
        if r["type"] == "reset_session":
            self.cached, self.objs = False, []
        if r["type"] == "add_prompt":
            if "points" in r:
                assert (
                    self.cached
                ), "No cached outputs found. Ensure normal propagation has run first to populate the cache."
                self.objs.append(r["obj_id"])
            if "text" in r:
                self.objs.append(0)
        return {}

    def handle_stream_request(self, r):
        self.cached = True
        for t in range(4):
            m = np.zeros((1, 8, 8), bool)
            m[0, 2:5, 2:5] = True
            masks = np.stack([m] * len(self.objs)) if self.objs else None
            yield {
                "frame_index": t,
                "outputs": {
                    "out_obj_ids": np.array(self.objs),
                    "out_binary_masks": masks,
                    "out_probs": np.ones(len(self.objs)),
                },
            }


def test_text_warm_fallback(monkeypatch):
    monkeypatch.setitem(sam3_session.STATE, "needs_warm", None)
    p = FakePredictor()
    s = sam3_session.SAM3Session(p, "v")
    s.warm_text = "cat"
    assert len(s.track_seed(1, points=[[0.3, 0.3]], labels=[1], obj_id=1000)) == 4
    assert sam3_session.STATE["needs_warm"] is True
    p.log.clear()
    assert len(s.track_seed(2, box_xyxy=[0.1, 0.1, 0.5, 0.5], obj_id=1001)) == 4
    assert p.log.count("add_prompt/text") == 1, p.log
