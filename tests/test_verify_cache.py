"""Verifier cache labelling (grv_sam3.pools.verify_cache): RLE J equals the dense reference."""

import json

import numpy as np
import pytest

from grv_sam3.data.gt import TrainSet, decode, encode, j_scores, label_of
from grv_sam3.pools import verify_cache as vc


@pytest.mark.parametrize("shape", [(8, 9), (4, 5)])
@pytest.mark.parametrize("k", [1, 2])
def test_rle_j_matches_dense(shape, k):
    rng = np.random.default_rng(42)
    targets = [
        [encode((rng.random(shape) > 0.7).astype("uint8")) if i % 3 else None for i in range(5)]
        for _ in range(k)
    ]
    seq = [encode((rng.random((8, 9)) > 0.7).astype("uint8")) if i % 2 else None for i in range(5)]
    got = vc.score_rles(seq, targets, (8, 9))
    want = j_scores([decode(x) for x in seq], [[decode(x) for x in t] for t in targets], (8, 9))
    assert np.allclose(got, want, atol=1e-12)


def test_labels_and_empty_iou():
    assert vc.rle_iou(None, None) == 1
    assert [label_of(x) for x in [0.1, 0.10001, 0.49999, 0.5]] == [0, -1, -1, 1]


def test_frame_order_and_mask_files(tmp_path):
    p = tmp_path / "Ref-Youtube-VOS/train"
    p.mkdir(parents=True)
    meta = {
        "videos": {
            "v": {"frames": ["00005", "00000"], "expressions": {"2": {"exp": "two"}, "10": {"exp": "ten"}}}
        }
    }
    (p / "meta_expressions.json").write_text(json.dumps(meta))
    ds = TrainSet("refytvos", str(tmp_path))
    assert ds.frames("v") == ["00000", "00005"]
    assert ds.expr_key("v", "10") == 0 and ds.expr_key("v", "2") == 1
    seq = [None, encode(np.ones((3, 4), dtype="uint8"))]
    vc.save_masks(tmp_path / "masks", seq, [1])
    assert (tmp_path / "masks/00001.png").exists() and not (tmp_path / "masks/00005.png").exists()
    with pytest.raises(ValueError):
        vc.positions(seq, (3, 4), 3)
