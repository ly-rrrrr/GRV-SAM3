"""Point prompts of the training pools ("separate" mode of grv_sam3.pipeline.runner) on a fake SAM3."""

from types import SimpleNamespace

import numpy as np
import pytest

from grv_sam3.pipeline import runner
from grv_sam3.pools import point_pools as pp
from grv_sam3.recall import sam3_session


@pytest.fixture
def heat(tmp_path):
    p = tmp_path / "heat.npz"
    np.savez(
        p,
        responses=np.ones((1, 4), np.float32),
        image_grid_thw=np.array([[1, 4, 4]]),
        merge=2,
        frame_stems=np.array(["00010"]),
    )
    return p


@pytest.fixture
def calls(monkeypatch):
    log = []

    class FakeSession:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def track_seed(self, t, **kw):
            log.append(t)
            return {t: np.ones((8, 8), bool)}

    monkeypatch.setattr(sam3_session, "SAM3Session", FakeSession)
    return log


PIPE = SimpleNamespace(sam3_recall=SimpleNamespace(predictor=None))
POS = {"00000": 0, "00010": 1}


def test_uncovered_region_gets_a_point(heat, calls):
    new, _ = runner.point_seeds(SimpleNamespace(**pp.PARAMS), PIPE, "video", {}, heat, POS, "person", True)
    assert new and calls == [1]  # frame 00010 is position 1


def test_covered_region_is_skipped(heat, calls):
    cands = {7: {1: np.ones((8, 8), bool)}}
    new, _ = runner.point_seeds(SimpleNamespace(**pp.PARAMS), PIPE, "video", cands, heat, POS, "person", True)
    assert not new and not calls


def test_response_frame_missing_from_video(heat):
    with pytest.raises(KeyError):
        runner.load_heat(heat, {"00000": 0})


def test_stale_output_is_rejected():
    d = {"provenance": {"a": 1}, "status": "ok", "rles": {"1000": [None, pp.encode(np.ones((8, 8), bool))]}}
    pp.valid_output(d, {"a": 1}, [8, 8], 2)
    with pytest.raises(ValueError):
        pp.valid_output(d, {"a": 2}, [8, 8], 2)
