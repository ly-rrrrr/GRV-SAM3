#!/usr/bin/env python3
"""ReasonVOS J / F / J&F, same protocol as VideoLISA evaluation/reason_vos/eval_reason_vos.py.

Per expression (vid_key = f"{source}_{vid}_{obj_id}", exp_id from the official meta):
  GT frames = sorted(os.listdir(Annotations/<vid_key>)) ending with png, read with cv2 grayscale;
  prediction = <pred_path>/<vid_key>/<exp_id>/<same file name>, read with cv2 grayscale;
  J = db_eval_iou(gt, pred).mean() over those frames, F = db_eval_boundary(gt, pred).mean()
  (grv_sam3.data.metrics, VideoLISA's metrics). Final J, F = plain mean over expressions, J&F = (J + F) / 2.

One difference, on purpose: the official script silently SKIPS an expression whose prediction folder is
missing (it then averages over fewer expressions) and crashes on a missing frame. Here a missing folder or
frame is an error unless --allow-missing, which scores it as an empty mask (never skipped) and lists it.
With complete predictions the numbers are identical to the official script.

  python -m grv_sam3.eval.reasonvos --data-root <ReasonVOS> --pred-path <out>/final --out <out>/final/eval_reasonvos.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from grv_sam3.data.reasonvos import load_official, vid_key


def _read_gray(p: str):
    try:
        import cv2

        return cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    except ImportError:  # CPU test machines without OpenCV: luminance like cv2's IMREAD_GRAYSCALE
        from PIL import Image

        if not os.path.isfile(p):
            return None
        with Image.open(p) as im:
            return np.array(im.convert("L"))


def _one(job):
    from grv_sam3.data.metrics import db_eval_boundary, db_eval_iou

    key, exp_id, mask_root, pred_root, allow_missing = job
    gt_dir = os.path.join(mask_root, key)
    pr_dir = os.path.join(pred_root, key, exp_id)
    names = [x for x in sorted(os.listdir(gt_dir)) if str(x).endswith("png")]
    g0 = _read_gray(os.path.join(gt_dir, names[0]))
    h, w = g0.shape
    gt = np.zeros((len(names), h, w), dtype=np.uint8)
    pr = np.zeros((len(names), h, w), dtype=np.uint8)
    missing = 0
    for i, n in enumerate(names):
        gt[i] = _read_gray(os.path.join(gt_dir, n))
        p = _read_gray(os.path.join(pr_dir, n))
        if p is None:
            missing += 1
            if not allow_missing:
                return key, exp_id, None, f"missing prediction {os.path.join(pr_dir, n)}"
            continue
        if p.shape != (h, w):
            return key, exp_id, None, f"prediction {os.path.join(pr_dir, n)} is {p.shape}, GT is {(h, w)}"
        pr[i] = p
    j = float(db_eval_iou(gt, pr).mean())
    f = float(db_eval_boundary(gt, pr).mean())
    return key, exp_id, (j, f, len(names), missing), None


def evaluate(
    data_root: str, pred_path: str, workers: int = 16, allow_missing: bool = False, only_videos: str = ""
) -> dict:
    root = Path(data_root)
    videos = load_official(root)
    if only_videos:  # evaluate a subset of the videos
        keep = {l.strip() for l in Path(only_videos).read_text(encoding="utf-8").splitlines() if l.strip()}
        unknown = keep - set(videos)
        if unknown:
            raise SystemExit(
                f"{len(unknown)} videos in {only_videos} are not in ReasonVOS, e.g. {sorted(unknown)[0]}"
            )
        videos = {v: d for v, d in videos.items() if v in keep}
    jobs, info = [], {}
    for vid, v in videos.items():
        for e in v["expressions"]:
            key = vid_key(v["source"], vid, e["obj_id"])
            name = f"{key}_{e['exp_id']}"  # the official result key
            info[name] = {"source": v["source"], "is_sent": bool(e.get("is_sent", False))}
            jobs.append((key, str(e["exp_id"]), str(root / "Annotations"), str(pred_path), allow_missing))
    res, errors, miss = {}, [], {}
    t0 = time.time()
    with Pool(max(1, workers)) as pool:
        for key, eid, r, err in pool.imap_unordered(_one, jobs, chunksize=4):
            name = f"{key}_{eid}"
            if err:
                errors.append(err)
                continue
            res[name] = [r[0], r[1]]
            if r[3]:
                miss[name] = f"{r[3]}/{r[2]} frames"
    if errors:
        raise SystemExit(
            f"{len(errors)} expressions cannot be scored, first: {errors[0]}\n"
            "(finish the run / export step, or pass --allow-missing to score them as empty)"
        )

    def agg(names):
        if not names:
            return {"n": 0}
        j = np.mean([res[n][0] for n in names]) * 100
        f = np.mean([res[n][1] for n in names]) * 100
        return {
            "n": len(names),
            "J": round(float(j), 2),
            "F": round(float(f), 2),
            "J&F": round(float((j + f) / 2), 2),
        }

    names = sorted(res)
    out = {
        "protocol": "VideoLISA eval_reason_vos.py (mean over expressions; J&F=(J+F)/2)",
        "only_videos": only_videos or None,
        "n_videos": len(videos),
        "n_jobs": len(jobs),
        "n_unique_results": len(res),
        **agg(names),
        "by_is_sent": {
            "sentence": agg([n for n in names if info[n]["is_sent"]]),
            "phrase": agg([n for n in names if not info[n]["is_sent"]]),
        },
        "by_source": {
            s: agg([n for n in names if info[n]["source"] == s])
            for s in sorted({i["source"] for i in info.values()})
        },
        "missing_frames_scored_empty": miss,
        "seconds": round(time.time() - t0, 1),
        "per_expression": {n: res[n] for n in names},
    }
    if len(res) != len(jobs):
        # two expressions with the same official (vid_key, exp_id): the official dict keeps one of them too
        out["note"] = f"{len(jobs) - len(res)} expressions share an official output key with another one"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="ReasonVOS/ (meta_expressions.json, Annotations/)")
    ap.add_argument("--pred-path", required=True, help="<pred>/<vid_key>/<exp_id>/<frame>.png")
    ap.add_argument("--out", required=True, help="result json")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument(
        "--only-videos", default="", help="file with one video name per line: evaluate only these videos"
    )
    a = ap.parse_args(argv)
    r = evaluate(a.data_root, a.pred_path, a.workers, a.allow_missing, a.only_videos)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[reasonvos] {a.pred_path}: J {r['J']:.2f}  F {r['F']:.2f}  J&F {r['J&F']:.2f}  "
        f"({r['n_unique_results']} expressions; sentence {r['by_is_sent']['sentence'].get('J&F')}, "
        f"phrase {r['by_is_sent']['phrase'].get('J&F')}) -> {a.out}"
    )
    if r["missing_frames_scored_empty"]:
        print(
            f"[reasonvos] WARNING {len(r['missing_frames_scored_empty'])} expressions had missing frames scored as empty"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
