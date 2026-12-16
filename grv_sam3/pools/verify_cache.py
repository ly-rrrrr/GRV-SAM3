"""Verifier training cache (CPU): text + point pools of every training expression, labelled with GT J.

For each expression the candidates are its text-pool tubes (SAM3 score order) followed by its point tubes.
Every candidate gets J_best (mean over ALL frames of the IoU with the best-matching target; empty-empty = 1)
and J_union; expressions without a positive (J >= 0.5) are not cached. Text tubes are written once per pool
and linked from each expression.

  python -m grv_sam3.pools.verify_cache --dataset revos [--limit 20]
"""

import argparse
import collections
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from PIL import Image
from pycocotools import mask as cm
import grv_sam3.pools.text_pools as rp
from grv_sam3.data.gt import TrainSet, VERIFY_SETS, decode, encode, fit, label_of, list_stems

from grv_sam3.paths import REPO_ROOT, WORK_DIR

POOLS = WORK_DIR / "point_pools"
GROUND_EXPORT = WORK_DIR / "ground_export" / "full"
VD = os.environ.get("VD", str(REPO_ROOT / "data" / "video_datas"))
VERSION = "pools-fullframe-jbest"


def coco(r):
    return dict(r, counts=r["counts"].encode("ascii")) if isinstance(r["counts"], str) else r


def area(r):
    return 0 if r is None else int(cm.area(coco(r)))


def aligned(r, shape):
    if r is None or list(r["size"]) == list(shape):
        return r
    return encode(fit(decode(r), shape))


def rle_iou(a, b):
    aa, bb = area(a), area(b)
    if not aa and not bb:
        return 1.0
    if not aa or not bb:
        return 0.0
    if a["size"] != b["size"]:
        raise ValueError("Unaligned IoU masks")
    return float(cm.iou([coco(a)], [coco(b)], [0])[0, 0])


def score_rles(seq, targets, shape):
    """Exactly j_scores semantics, without holding decoded full videos in RAM."""
    if not targets or not seq:
        return 0.0, 0.0
    if any(len(t) != len(seq) for t in targets):
        raise ValueError("GT frame count mismatch")
    sums = np.zeros(len(targets), dtype=np.float64)
    union_sum = 0.0
    for f, cand in enumerate(seq):
        gt = [aligned(t[f], shape) for t in targets]
        for k, g in enumerate(gt):
            sums[k] += rle_iou(cand, g)
        rs = [coco(g) for g in gt if g is not None]
        union = cm.merge(rs) if rs else None
        union_sum += rle_iou(cand, union)
    return float(union_sum / len(seq)), float(sums.max() / len(seq))


def positions(seq, shape, T):
    if len(seq) != T:
        raise ValueError("Candidate frame count mismatch")
    out = []
    for i, r in enumerate(seq):
        if r is not None:
            if list(r["size"]) != list(shape):
                raise ValueError("Candidate resolution mismatch")
            if area(r):
                out.append(i)
    return out


def save_masks(dest, seq, indices):
    dest.mkdir(parents=True, exist_ok=True)
    for t in indices:
        p = dest / f"{t:05d}.png"
        Image.fromarray(decode(seq[t]).astype(np.uint8) * 255).save(p)


def point_data(j, eid, text_hash, plan):
    p = POOLS / "pools" / j["dataset"] / j["video_id"] / f"{eid}.json.gz"
    if not p.exists():
        return None, p
    d = rp.read_pool(p)
    heat = GROUND_EXPORT / j["dataset"] / "npz" / j["video_id"] / f"{eid}.npz"
    expected = dict(
        signature=plan["signature"],
        text_path=j["target"],
        text_sha256=text_hash,
        heat_path=str(heat),
        heat_sha256=rp.digest(heat),
        frames=j["frames"],
        exp_id=str(eid),
    )
    if d.get("status") != "ok" or d.get("provenance") != expected:
        raise ValueError(f"Point provenance mismatch: {p}")
    if d.get("video_id") != j["video_id"] or str(d.get("exp_id")) != str(eid) or d.get("word") != j["word"]:
        raise ValueError("Point identity mismatch")
    if len(d["rles"]) > 3 or any(int(o) < 1000 for o in d["rles"]):
        raise ValueError("Point IDs/budget mismatch")
    return d, p


def build(a):
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / f"{a.dataset}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    print(f"[start] {a.dataset}: building the verifier cache from the pools", flush=True)
    plan = json.loads((POOLS / "plan.json").read_text())
    ds = TrainSet(a.dataset, a.video_datas)
    provenance = dict(
        version=VERSION,
        plan_sha256=rp.digest(POOLS / "plan.json"),
        meta_sha256=rp.digest(ds.meta_path),
        gt_sha256=rp.digest(ds.md_path),
        code_sha256=rp.digest(__file__),
        gt_code_sha256=rp.digest(REPO_ROOT / "grv_sam3/data/gt.py"),
        scope="official train split; expressions with text and point pools",
        positive=0.5,
        negative=0.1,
        max_expressions=a.limit,
    )
    state = out / a.dataset
    state.mkdir(exist_ok=True)
    manifest = state / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != provenance:
        raise ValueError("Cache manifest changed")
    rp.atomic(manifest, provenance)
    donepath = state / "done.jsonl"
    done = {}
    if donepath.exists():
        for line in donepath.read_text().splitlines():
            rec = json.loads(line)
            done[rec["key"]] = rec
    jobs = [j for j in plan["jobs"] if j["dataset"] == a.dataset]
    seen = set()
    total = sum(len(j["expression_ids"]) for j in jobs)
    start = time.monotonic()
    count = 0
    for j in jobs:
        if a.limit and count >= a.limit:
            break
        vid = j["video_id"]
        T = len(j["frames"])
        shape = j["hw"]
        if ds.frames(vid) != j["frames"] or list_stems(j["video_dir"]) != j["frames"]:
            raise ValueError(f"Frame ordering mismatch {vid}")
        text = None
        text_hash = None
        text_idx = {}
        for eid in j["expression_ids"]:
            if a.limit and count >= a.limit:
                break
            count += 1
            key = f"{vid}/{eid}"
            if key in seen:
                raise ValueError("Duplicate expression in frozen plan")
            seen.add(key)
            if key in done:
                if done[key]["status"] == "ok":
                    saved = state / "train_root/train" / vid / str(eid) / "meta.json"
                    if (
                        not saved.exists()
                        or json.loads(saved.read_text()).get("provenance", {}).get("cache") != provenance
                    ):
                        raise ValueError(f"Completed cache missing or changed: {key}")
                continue
            t0 = time.monotonic()
            rec = dict(key=key, video_id=vid, exp_id=str(eid))
            pointpath = POOLS / "pools" / a.dataset / vid / f"{eid}.json.gz"
            if not pointpath.exists():
                rec["status"] = "missing_point_excluded"
            else:
                if text is None:
                    text = rp.read_pool(j["target"])
                    if not rp.compatible(text, j):
                        raise ValueError("Text provenance mismatch")
                    text_hash = rp.digest(j["target"])
                    text_idx = {o: positions(s, shape, T) for o, s in text["rles"].items()}
                point, _ = point_data(j, eid, text_hash, plan)
                if set(text["rles"]) & set(point["rles"]):
                    raise ValueError("Candidate ID collision")
                tubes = {**text["rles"], **point["rles"]}
                fidx = {**text_idx, **{o: positions(s, shape, T) for o, s in point["rles"].items()}}
                # Drop entirely empty tubes, matching load_text_pool / inference behavior.
                tubes = {o: s for o, s in tubes.items() if fidx[o]}
                order = sorted(
                    (o for o in text["rles"] if o in tubes),
                    key=lambda o: (-float(text["score_sums"][o]), int(o)),
                )
                order += sorted((o for o in point["rles"] if o in tubes), key=int)
                targets = ds.target_rles(vid, str(eid))
                if not targets or not any(area(r) for t in targets for r in t):
                    rec["status"] = "no_gt"
                else:
                    scores = {o: score_rles(tubes[o], targets, shape) for o in order}
                    jm = {o: v[1] for o, v in scores.items()}
                    ju = {o: v[0] for o, v in scores.items()}
                    npos = sum(label_of(v) == 1 for v in jm.values())
                    rec.update(
                        n_word=sum(o in text["rles"] for o in order),
                        n_seed=sum(o in point["rles"] for o in order),
                        n_pos=npos,
                        max_j=max(jm.values(), default=0.0),
                        n_candidates=len(order),
                    )
                    if not npos:
                        rec["status"] = "no_positive" if order else "no_candidate"
                    else:
                        dest = state / "train_root/train" / vid / str(eid)
                        tmp = dest.with_name(dest.name + ".incomplete")
                        if tmp.exists():
                            shutil.rmtree(tmp)
                        (tmp / "masks").mkdir(parents=True)
                        for o in order:
                            if o in text["rles"]:
                                # A text tube is identical for every expression sharing this pool.
                                shared = out / "shared_text_masks" / a.dataset / j["key"] / f"obj_{o}"
                                marker = shared / "COMPLETE.json"
                                identity = dict(text_sha256=text_hash, indices=fidx[o])
                                if marker.exists():
                                    if json.loads(marker.read_text()) != identity:
                                        raise ValueError("Shared mask provenance mismatch")
                                else:
                                    save_masks(shared, tubes[o], fidx[o])
                                    rp.atomic(marker, identity)
                                os.symlink(os.path.relpath(shared, tmp / "masks"), tmp / "masks" / f"obj_{o}")
                            else:
                                save_masks(tmp / "masks" / f"obj_{o}", tubes[o], fidx[o])
                        meta = dict(
                            video_id=vid,
                            exp_id=int(eid),
                            expression=ds.videos[vid]["expressions"][str(eid)]["exp"],
                            category=j["word"],
                            sam3_prompt_source="ground",
                            frame_pad=5,
                            num_frames_video=T,
                            obj_ids=[int(o) for o in order],
                            iou_map=jm,
                            j_union=ju,
                            frame_indices={o: fidx[o] for o in order},
                            source={o: "word" if o in text["rles"] else "seed" for o in order},
                            score_sum={o: text["score_sums"].get(o) for o in order},
                            video_path=j["video_dir"],
                            frame_stems=j["frames"],
                            gt_num_targets=len(targets),
                            j_definition="mean over ALL frames; empty-empty=1; iou_map=J_best",
                            provenance=dict(
                                cache=provenance, text_sha256=text_hash, point_sha256=rp.digest(pointpath)
                            ),
                        )
                        rp.atomic(tmp / "meta.json", meta)
                        if dest.exists():
                            if json.loads((dest / "meta.json").read_text()) != meta:
                                raise ValueError(f"Untracked cache differs: {dest}")
                            shutil.rmtree(tmp)
                        else:
                            tmp.rename(dest)
                        rec["status"] = "ok"
            rec["seconds"] = round(time.monotonic() - t0, 3)
            with donepath.open("a") as f:
                f.write(json.dumps(rec) + "\n")
                f.flush()
            done[key] = rec
            if count % 20 == 0 or a.limit:
                print(
                    f'[{a.dataset} {count}/{min(total,a.limit) if a.limit else total}] {rec["status"]} {key} elapsed={(time.monotonic()-start)/60:.1f}m',
                    flush=True,
                )
    statuses = collections.Counter(r["status"] for r in done.values())
    summary = dict(
        dataset=a.dataset,
        processed=len(done),
        statuses=dict(statuses),
        official_expressions=ds.n_expressions(),
        missing_text_excluded=ds.n_expressions() - total,
        smoke=bool(a.limit),
        elapsed_seconds=time.monotonic() - start,
    )
    if not a.limit and len(done) != total:
        raise ValueError("Incomplete conversion")
    rp.atomic(state / "summary.json", summary)
    rp.atomic(state / "COMPLETE.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=VERIFY_SETS, required=True)
    p.add_argument("--video-datas", default=VD)
    p.add_argument("--out", default=str(WORK_DIR / "verify" / "cache"))
    p.add_argument("--limit", type=int, default=0)
    build(p.parse_args())
