"""ReasonVOS on a fake dataset: data check, meta conversion, metric (against the VideoLISA loop) and the
runner's ReasonVOS output format."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from grv_sam3.data import reasonvos as D
from grv_sam3.data.metrics import db_eval_boundary, db_eval_iou
from grv_sam3.eval import reasonvos as E
from grv_sam3.pipeline import reasonvos as R
from grv_sam3.pipeline import runner

H, W = 36, 48
RNG = np.random.default_rng(0)
VIDEOS = {  # vid: (source, n_frames, objects)
    "a1b2c3d4e5f6": ("MeViS", 5, [1, 2]),
    "ArgoVerse_side_view_01": ("BURST", 4, [7]),  # underscores inside the video name
    "0f1e2d3c": ("MOSE", 6, [1]),
}


def box(t, x0, y0, w=12, h=10, shift=2):
    m = np.zeros((H, W), np.uint8)
    x = min(x0 + shift * t, W - w)
    m[y0 : y0 + h, x : x + w] = 1
    return m


def make_dataset(root: Path):
    meta = {"videos": {}}
    for vid, (src, n, objs) in VIDEOS.items():
        fd = root / "JPEGImages" / vid
        fd.mkdir(parents=True)
        stems = [f"{i:05d}" for i in range(n)]
        base = RNG.integers(0, 255, (H, W, 3), dtype=np.uint8)
        for i, s in enumerate(stems):
            Image.fromarray(np.roll(base, i, axis=1)).save(fd / f"{s}.jpg", quality=95)
        exps = []
        for k, o in enumerate(objs):
            key = D.vid_key(src, vid, o)
            ad = root / "Annotations" / key
            ad.mkdir(parents=True)
            # BURST-style: object 7 is annotated on every other frame only
            for i, s in enumerate(stems):
                if o == 7 and i % 2:
                    continue
                Image.fromarray(box(i, 4 + 20 * k, 6 + 10 * k) * 255).save(ad / f"{s}.png")
            # the same exp_id 0 for different objects of one video (as in the real meta)
            exps.append(
                {
                    "obj_id": o,
                    "exp_id": 0,
                    "exp_text": f"the thing number {o} that moves",
                    "is_sent": bool(k % 2 == 0),
                }
            )
            exps.append({"obj_id": o, "exp_id": 1, "exp_text": f"object {o}", "is_sent": False})
        meta["videos"][vid] = {"source": src, "frames": stems, "expressions": exps}
    (root / "meta_expressions.json").write_text(json.dumps(meta))
    return meta


def write_pred(root: Path, pred: Path, fn):
    """fn(gt_mask uint8 0/1, t) -> pred 0/1; writes the official layout for every JPEG frame."""
    for vid, v in D.load_official(root).items():
        stems = D.sorted_stems(root / "JPEGImages" / vid)
        for e in v["expressions"]:
            key = D.vid_key(v["source"], vid, e["obj_id"])
            d = pred / key / str(e["exp_id"])
            d.mkdir(parents=True, exist_ok=True)
            for t, s in enumerate(stems):
                g = root / "Annotations" / key / f"{s}.png"
                gm = (
                    (np.array(Image.open(g)) > 0).astype(np.uint8)
                    if g.is_file()
                    else np.zeros((H, W), np.uint8)
                )
                Image.fromarray(fn(gm, t).astype(np.uint8) * 255).save(d / f"{s}.png")


def official_reference(root: Path, pred: Path):
    """The loop of VideoLISA eval_reason_vos.py, single process (dict keyed like the official one)."""
    out = {}
    for vid, v in D.load_official(root).items():
        for e in v["expressions"]:
            key = D.vid_key(v["source"], vid, e["obj_id"])
            gt_dir, pr_dir = root / "Annotations" / key, pred / key / str(e["exp_id"])
            names = [x for x in sorted(p.name for p in gt_dir.iterdir()) if x.endswith("png")]
            gt = np.stack([np.array(Image.open(gt_dir / n).convert("L")) for n in names])
            pr = np.stack([np.array(Image.open(pr_dir / n).convert("L")) for n in names])
            out[f"{key}_{e['exp_id']}"] = [db_eval_iou(gt, pr).mean(), db_eval_boundary(gt, pr).mean()]
    j = np.mean([x[0] for x in out.values()])
    f = np.mean([x[1] for x in out.values()])
    return j * 100, f * 100, (j + f) * 50


def test_check_and_normalize(tmp_path):
    tmp = tmp_path
    root = tmp / "ReasonVOS"
    make_dataset(root)
    errors, warns, st = D.check(root)
    assert not errors, errors
    assert st["videos"] == 3 and st["expressions"] == 8 and st["objects"] == 4, st
    assert st["gt_subset_frames"] == 1, st
    meta = D.normalize(root)["videos"]
    v = meta["ArgoVerse_side_view_01"]
    assert list(v["expressions"]) == ["0", "1"]
    assert v["expressions"]["0"]["anno_id"] == "BURST_ArgoVerse_side_view_01_7"
    # exp_id 0 is reused by objects 1 and 2 of the MeViS video; our ids stay unique
    m = meta["a1b2c3d4e5f6"]["expressions"]
    assert [m[k]["exp_id"] for k in sorted(m)] == ["0", "1", "0", "1"]
    assert len({(x["anno_id"], x["exp_id"]) for x in m.values()}) == 4


def test_check_catches_problems(tmp_path):
    tmp = tmp_path
    root = tmp / "ReasonVOS"
    make_dataset(root)
    shutil.rmtree(root / "Annotations" / "MOSE_0f1e2d3c_1")
    Image.fromarray(np.zeros((H + 2, W), np.uint8)).save(
        root / "Annotations" / "MeViS_a1b2c3d4e5f6_1" / "00000.png"
    )
    meta = json.loads((root / "meta_expressions.json").read_text())
    meta["videos"]["0f1e2d3c"]["expressions"].append(dict(meta["videos"]["0f1e2d3c"]["expressions"][0]))
    (root / "meta_expressions.json").write_text(json.dumps(meta))
    errors, _, _ = D.check(root)
    txt = "\n".join(errors)
    assert "Annotations/MOSE_0f1e2d3c_1 missing" in txt, txt
    assert "GT size" in txt, txt
    assert "official output path" in txt, txt


def test_eval_matches_official(tmp_path):
    tmp = tmp_path
    root = tmp / "ReasonVOS"
    make_dataset(root)
    perfect = tmp / "perfect"
    write_pred(root, perfect, lambda g, t: g)
    r = E.evaluate(str(root), str(perfect), workers=2)
    assert r["J"] == 100.0 and r["F"] == 100.0 and r["n_unique_results"] == 8, r
    noisy = tmp / "noisy"

    def shift(g, t):
        out = np.roll(g, 3 + t, axis=1)
        if t == 2:
            out[:] = 0
        return out

    write_pred(root, noisy, shift)
    r = E.evaluate(str(root), str(noisy), workers=2)
    j, f, jf = official_reference(root, noisy)
    assert (
        abs(r["J"] - round(j, 2)) < 1e-9
        and abs(r["F"] - round(f, 2)) < 1e-9
        and abs(r["J&F"] - round(jf, 2)) < 1e-9
    ), (r, j, f, jf)
    assert 0 < r["J"] < 100
    assert set(r["by_source"]) == {"MeViS", "BURST", "MOSE"} and r["by_is_sent"]["sentence"]["n"] == 3
    # subset
    lst = tmp / "only.txt"
    lst.write_text("0f1e2d3c\n")
    r2 = E.evaluate(str(root), str(noisy), workers=1, only_videos=str(lst))
    assert r2["n_unique_results"] == 2 and r2["n_videos"] == 1


def test_eval_fails_closed_on_missing(tmp_path):
    tmp = tmp_path
    root = tmp / "ReasonVOS"
    make_dataset(root)
    pred = tmp / "pred"
    write_pred(root, pred, lambda g, t: g)
    (pred / "BURST_ArgoVerse_side_view_01_7" / "1" / "00002.png").unlink()
    shutil.rmtree(pred / "MOSE_0f1e2d3c_1" / "0")
    with pytest.raises(SystemExit, match="cannot be scored"):
        E.evaluate(str(root), str(pred), workers=1)
    r = E.evaluate(str(root), str(pred), workers=1, allow_missing=True)
    assert r["n_unique_results"] == 8  # scored as empty, never skipped
    assert len(r["missing_frames_scored_empty"]) == 2 and r["J"] < 100


def test_runner_output_format(tmp_path):
    tmp = tmp_path
    root = tmp / "ReasonVOS"
    make_dataset(root)
    out = tmp / "run"
    assert R.main(["prepare", "--data-root", str(root), "--out", str(out)]) == 0
    assert (out / "meta.json").is_file() and (out / "check.md").is_file()
    ds = runner.DATASETS["reasonvos"](str(root), "", str(out / "meta.json"))
    vids = ds.videos()
    vid = "ArgoVerse_side_view_01"
    frames = vids[vid]["frames"]
    pos_of = {s: i for i, s in enumerate(frames)}
    assert ds.video_dir(vid).endswith("JPEGImages/ArgoVerse_side_view_01")
    # two selected objects in frame 0 -> union; frame 1 nothing
    a, b = box(0, 0, 0), box(0, 30, 20)
    ds.write(
        out, "final", vid, "0", frames, pos_of, {0: {3: a[None].astype(bool), 5: b.astype(bool)}}, H, W, "x"
    )
    p = out / "final" / "BURST_ArgoVerse_side_view_01_7" / "0"
    m0 = np.array(Image.open(p / "00000.png"))
    assert set(np.unique(m0)) == {0, 255} and (m0 > 0).sum() == a.sum() + b.sum()
    assert not np.array(Image.open(p / "00001.png")).any()
    assert ds.is_written(out, "final", vid, "0", frames) and not ds.is_written(out, "final", vid, "1", frames)
    gt = ds.gt_loader()(vid, "0", frames)
    assert sorted(gt) == [0, 2], sorted(gt)  # only the annotated frames
    # export reports the missing expressions (exit code 2)
    with pytest.raises(SystemExit) as e:
        runner.main(
            [
                "export",
                "--dataset",
                "reasonvos",
                "--data-root",
                str(root),
                "--meta-file",
                str(out / "meta.json"),
                "--out",
                str(out),
            ]
        )
    assert e.value.code == 2
    miss = (out / "final" / "missing.txt").read_text().split()
    assert len(miss) == 7 and f"{vid}/0" not in miss, miss
    # a full run's worth of predictions -> export rc 0 -> evaluate -> summary
    for v, d in vids.items():
        fr = d["frames"]
        po = {s: i for i, s in enumerate(fr)}
        for eid, info in d["expressions"].items():
            g = ds.gt_loader()(v, eid, fr)
            for row in ("words", "final"):
                ds.write(out, row, v, eid, fr, po, {t: {0: m} for t, m in g.items()}, H, W, info["exp"])
    with pytest.raises(SystemExit) as e:
        runner.main(
            [
                "export",
                "--dataset",
                "reasonvos",
                "--data-root",
                str(root),
                "--meta-file",
                str(out / "meta.json"),
                "--out",
                str(out),
            ]
        )
    assert e.value.code == 0
    for row in ("words", "final"):
        assert (
            E.main(
                [
                    "--data-root",
                    str(root),
                    "--pred-path",
                    str(out / row),
                    "--out",
                    str(out / row / "eval_reasonvos.json"),
                    "--workers",
                    "1",
                ]
            )
            == 0
        )
    rec = {
        "key": "x/0",
        "num_targets": 1,
        "cand_ids": [0],
        "point_ids": [1000],
        "final_selected": [1000],
        "pool_j_words": 0.4,
        "pool_j_final": 0.9,
    }
    (out / "scores.jsonl").write_text(json.dumps(rec) + "\n")
    R.main(["summary", "--out", str(out)])
    s = (out / "summary.md").read_text()
    assert "**100.00**" in s and "0.00% → 100.00%" in s, s
