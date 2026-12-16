"""Text-pool validation and storage (grv_sam3.pools.text_pools)."""

import copy

import numpy as np
import pytest

from grv_sam3.data.gt import encode
from grv_sam3.pools import text_pools as tp
from grv_sam3.pools.text_pool_io import load_text_pool

JOB = dict(
    video_id="v", word="person", frames=["00000", "00005"], hw=[3, 4], signature={"v": 1}, dataset="refytvos"
)


def pool():
    return dict(
        video_id="v",
        word="person",
        n_frames=2,
        config={"recall_top_k": tp.RECALL_TOP_K, "keep_top_k": tp.KEEP_TOP_K},
        keep=["1"],
        rles={"1": [encode(np.ones((3, 4), dtype=bool)), None]},
        score_sums={"1": 0.5},
        error=None,
        provenance=tp.provenance_of(JOB),
    )


def test_matching_pool_is_reused():
    assert tp.compatible(pool(), JOB)
    assert tp.compatible(dict(pool(), keep=[], rles={}, score_sums={}), JOB)  # empty recall is a valid result


@pytest.mark.parametrize(
    "field,value", [("frames", ["00005", "00000"]), ("dataset", "davis17"), ("signature", {"v": 2})]
)
def test_other_job_is_not_reused(field, value):
    assert not tp.compatible(pool(), dict(JOB, **{field: value}))


def test_pool_without_provenance_is_not_reused():
    d = pool()
    del d["provenance"]
    assert not tp.compatible(d, JOB)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda x: x.update(error="OOM"),
        lambda x: x.update(n_frames=1),
        lambda x: x.update(score_sums={}),
        lambda x: x.update(rles={"1": [None]}),
    ],
)
def test_broken_pool_is_rejected(mutate):
    d = copy.deepcopy(pool())
    mutate(d)
    with pytest.raises(ValueError):
        tp.check_pool(d, JOB)


def test_roundtrip_and_loader(tmp_path):
    p = tmp_path / "x.json.gz"
    tp.write_pool(p, pool())
    assert tp.read_pool(p) == pool()
    tubes, scores = load_text_pool(p)
    assert list(tubes) == [1] and list(tubes[1]) == [0] and scores[1] == 0.5
