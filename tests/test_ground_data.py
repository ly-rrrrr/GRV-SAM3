"""Ground training records (grv_sam3.labels.ground_data): object words, negatives, per-expression frames."""

import json
from collections import Counter

import pytest

from grv_sam3.labels import ground_data as G


@pytest.fixture
def words(tmp_path):
    p = tmp_path / "objects_labelled.jsonl"
    p.write_text(
        "\n".join(
            [
                json.dumps(dict(obj_key="V/1", video_id="V", anno_id="1", status="ok", category="person")),
                json.dumps(dict(obj_key="V/2", video_id="V", anno_id="2", status="error")),
                json.dumps(dict(obj_key="V/2", video_id="V", anno_id="2", status="ok", category="dog")),
                json.dumps(dict(obj_key="V/3", video_id="V", anno_id="3", status="ok", category="person")),
                '{"obj_key": "V/4", "vid',
            ]
        )
        + "\n"
    )  # a broken last line is skipped
    return G.load_object_words(p)


def test_object_words(words):
    assert words == {("V", "1"): "person", ("V", "2"): "dog", ("V", "3"): "person"}


def test_negatives_from_object_words(words):
    rles = {1: [], 2: [], 3: [], 5: []}
    recs = [
        dict(video_id="V", obj_id="1", target_group="person", _obj_rles=rles, _neg=[], _ign=[]),
        dict(video_id="V", obj_id="1,3", target_group="person", _obj_rles=rles, _neg=[], _ign=[2]),
    ]
    st = Counter()
    G.object_word_negatives(recs, words, lambda x: x, st)
    assert recs[0]["_neg"] == [2] and recs[0]["_ign"] == [3]  # same word -> ignored; object 5 has no word
    assert recs[1]["_neg"] == [2] and recs[1]["_ign"] == []
    assert st["other_without_word"] == 2 and st["targets"] == 3 and st["target_has_object_word"] == 3


def builder(tmp_path, words, jitter="revos"):
    labels = tmp_path / "labels"
    labels.mkdir(exist_ok=True)
    (labels / "mevis_davis_accepted.json").write_text(json.dumps({"records": []}))
    (labels / "revos_holdout.jsonl").write_text(json.dumps({"video_id": "H"}) + "\n")
    (labels / "refytvos_holdout.jsonl").write_text("")
    revos = tmp_path / "revos_labels.json"
    revos.write_text(
        json.dumps({"records": [dict(video_id="V", exp_id=i, category="person") for i in range(4)]})
    )
    return G.GroundDataBuilder(revos, words, labels, jitter)


def base_record(exp_id, split="train"):
    T = 12
    return dict(
        dataset="revos",
        video_id="V",
        exp_id=exp_id,
        split=split,
        expression="x",
        category="person",
        target_group="person",
        obj_id="1",
        _union=[{"size": [2, 2], "counts": "0"}] * T,
        _visible=list(range(T)),
        _neg=[],
        _ign=[],
        _frames=[f"{t:05d}" for t in range(T)],
        _paths=[f"{t:05d}.jpg" for t in range(T)],
        _obj_rles={},
        _T=T,
    )


def test_each_train_expression_gets_its_own_frames(tmp_path, words):
    b = builder(tmp_path, words)
    rs = [b.record(base_record(i), 0, set()) for i in range(4)]
    assert all(r["sample_id"].endswith(":r0") and r["repeat_k"] == 0 for r in rs)
    assert len({tuple(r["mask_frame_indices"]) for r in rs}) == 4  # same target, different frame triples
    assert b.record(base_record(0, "holdout"), 0, set())["mask_frame_indices"] == [
        0,
        6,
        11,
    ]  # held out: even frames
    div = G._frame_diversity([dict(r, dataset="revos") for r in rs])
    assert div == {"targets": 1, "mean_expressions": 4.0, "mean_distinct_frame_sets": 4.0}


def test_no_jitter_keeps_even_frames(tmp_path, words):
    b = builder(tmp_path, words, "none")
    assert b.record(base_record(0), 0, set())["mask_frame_indices"] == [0, 6, 11]
