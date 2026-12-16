"""Joint propagation of point prompts (grv_sam3.pipeline.runner.propagate_points_jointly) on a fake SAM3."""

import numpy as np
import pytest

from grv_sam3.pipeline.runner import POINT_BASE, propagate_points_jointly


class FakeSession:
    """Records requests; every added object is returned on every frame except object 1001 on frame 0."""

    def __init__(self, frames_returned=7):
        self.p, self.sid = self, "test"
        self.requests, self.calls = [], []
        self.frames_returned = frames_returned

    def reset(self):
        pass

    def handle_request(self, r):
        self.requests.append(r)

    def handle_stream_request(self, r):
        self.calls.append(r)
        for t in range(self.frames_returned):
            ids = [x["obj_id"] for x in self.requests if not (t == 0 and x["obj_id"] == POINT_BASE + 1)]
            yield dict(
                frame_index=t,
                outputs=dict(out_obj_ids=np.array(ids), out_binary_masks=np.ones((len(ids), 4, 5), bool)),
            )


def test_points_on_different_frames_share_one_propagation():
    s = FakeSession()
    out = propagate_points_jointly(s, [(1, (0.2, 0.3)), (5, (0.6, 0.7))], 7)
    assert [r["frame_index"] for r in s.requests] == [1, 5]
    assert [r["obj_id"] for r in s.requests] == [POINT_BASE, POINT_BASE + 1]
    assert all("text" not in r for r in s.requests)
    assert len(s.calls) == 1 and s.calls[0]["propagation_direction"] == "both"
    assert sorted(out[POINT_BASE + 1]) == list(range(7))
    assert not out[POINT_BASE + 1][0].any() and out[POINT_BASE + 1][1].all()


def test_missing_frame_is_an_error():
    with pytest.raises(RuntimeError):
        propagate_points_jointly(FakeSession(frames_returned=6), [(1, (0.2, 0.3))], 7)


def test_no_seeds():
    assert propagate_points_jointly(FakeSession(), [], 7) == {}
