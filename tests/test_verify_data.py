"""Verifier training data: a fake candidate cache -> grv_sam3.pools.verify_config -> the training dataset."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from grv_sam3.pools import verify_config
from grv_sam3.verify.dataset import VerifyDataset
from grv_sam3.verify.train_data import build_training_dataset

H, W, T = 24, 32, 6


def make_split(data_root: Path, cache_root: Path, video="v0", expressions=("the red car", "a dog running")):
    frames = data_root / "train" / "JPEGImages" / video
    frames.mkdir(parents=True)
    for t in range(T):
        Image.fromarray(np.full((H, W, 3), 40 * t, np.uint8)).save(frames / f"{t:05d}.jpg")
    exps = {str(i): {"exp": e} for i, e in enumerate(expressions)}
    (data_root / "train" / "meta_expressions.json").write_text(
        json.dumps({"videos": {video: {"expressions": exps}}})
    )
    for eid in exps:
        d = cache_root / "train" / video / eid
        ious = {"1": 0.9, "2": 0.0, "3": 0.3}
        for o in ious:
            md = d / "masks" / f"obj_{o}"
            md.mkdir(parents=True)
            for t in range(T):
                m = np.zeros((H, W), np.uint8)
                m[4:12, 4 + 4 * int(o) : 12 + 4 * int(o)] = 255
                Image.fromarray(m).save(md / f"{t:05d}.png")
        meta = dict(
            video_id=video,
            exp_id=int(eid),
            expression=exps[eid]["exp"],
            frame_pad=5,
            obj_ids=[1, 2, 3],
            iou_map=ious,
            frame_indices={o: list(range(T)) for o in ious},
            video_path=str(frames),
        )
        (d / "meta.json").write_text(json.dumps(meta))


def base_cfg(data_root):
    return {
        "model": {"mllm_path": "unused"},
        "pipeline": {"num_tube_frames": 8, "dtype": "bfloat16"},
        "dataset": {"name": "davis17", "data_root": str(data_root), "split": "train"},
    }


def test_listwise_item(tmp_path):
    make_split(tmp_path / "data", tmp_path / "cache")
    ds = VerifyDataset(
        base_cfg(tmp_path / "data"), {"num_frames": 4, "offline_cache_root": str(tmp_path / "cache")}
    )
    assert len(ds) == 2
    item = ds[1]
    assert item["expression"] == "a dog running" and [c["obj_id"] for c in item["candidates"]] == [1, 2, 3]
    assert all(len(c["frames"]) == 4 for c in item["candidates"])
    assert item["pos_obj_ids"] == [1] and item["neg_obj_ids"] == [2]
    # colour words switch the drawing from a mask overlay to a box: the overlay tints pixels inside the mask
    red = ds[0]["candidates"][0]["frames"][1]
    plain = item["candidates"][0]["frames"][1]
    assert np.asarray(red)[8, 9].tolist() != np.asarray(plain)[8, 9].tolist()


def test_missing_cache_fails(tmp_path):
    make_split(tmp_path / "data", tmp_path / "cache")
    with pytest.raises(FileNotFoundError):
        VerifyDataset(base_cfg(tmp_path / "data"), {"offline_cache_root": str(tmp_path / "nowhere")})


def test_config_from_caches(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    bases = {}
    for name in ("mevis", "davis17"):
        make_split(tmp_path / "data" / name, cache / name / "train_root", video=f"{name}_v")
        p = tmp_path / f"base_{name}.yaml"
        p.write_text(
            yaml.safe_dump(
                dict(
                    base_cfg(tmp_path / "data" / name),
                    dataset=dict(name=name, data_root=str(tmp_path / "data" / name), split="train"),
                )
            )
        )
        bases[name] = str(p)
    monkeypatch.setattr(verify_config, "BASE", bases)
    out = tmp_path / "train.yaml"
    verify_config.main(["--cache", str(cache), "--datasets", "mevis,davis17", "--out", str(out)])
    cfg = yaml.safe_load(out.read_text())
    base = yaml.safe_load(Path(bases["mevis"]).read_text())
    dataset, infos = build_training_dataset(base, cfg["data"], str(tmp_path), str(tmp_path))
    assert [i["name"] for i in infos] == ["mevis", "davis17"] and len(dataset) == 4
    mevis = dataset.datasets[0]
    assert (mevis.pos_iou, mevis.neg_iou) == (0.2, 0.05)  # MeViS uses its own thresholds
    assert mevis[0]["pos_obj_ids"] == [1, 3]
