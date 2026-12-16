"""Concept (text) candidate pools on the training videos: SAM3-DMS recall of each Ground word.

One pool per unique (video, Ground word): SAM3 recalls up to 24 instances and the 7 with the largest
summed score are kept, exactly as at inference. Every expression of that video with that word shares
the pool. Pools contain no GT and no point seeds.

  python -m grv_sam3.pools.text_pools plan                    # needs the Ground export (COMPLETE)
  python -m grv_sam3.pools.text_pools build --shard 0 --shards 2
  python -m grv_sam3.pools.text_pools index                   # validates every pool -> expression_index.json
"""

import argparse
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

from grv_sam3.data.gt import VERIFY_SETS, TrainSet
from grv_sam3.paths import PRETRAINED_DIR, REPO_ROOT, SAM3_DMS_DIR, WORK_DIR

RECALL_TOP_K, KEEP_TOP_K = 24, 7


def digest(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def norm(word: str) -> str:
    return " ".join(word.strip().lower().split())


def read_pool(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def write_pool(path, d) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(d, f)
    tmp.replace(path)


def atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def config(checkpoint) -> dict:
    """Recall settings plus hashes of the SAM3 checkpoint and of all code the pools depend on."""
    sources = [
        REPO_ROOT / "grv_sam3" / "pipeline" / "core.py",
        REPO_ROOT / "grv_sam3" / "recall" / "concept_recall.py",
    ]
    sources += sorted((SAM3_DMS_DIR / "sam3").rglob("*.py"))
    if len(sources) < 3:
        raise ValueError(f"SAM3-DMS source tree missing under {SAM3_DMS_DIR}")
    return dict(
        backend="DMSConceptRecall",
        recall_top_k=RECALL_TOP_K,
        keep_top_k=KEEP_TOP_K,
        checkpoint_sha256=digest(checkpoint),
        source_sha256=stable({str(p.relative_to(REPO_ROOT)): digest(p) for p in sources}),
        async_loading_frames=True,
        offload_video_to_cpu=True,
        offload_output_to_cpu_for_eval=True,
        dtype="bfloat16",
    )


def check_pool(d, job) -> None:
    """Reject failures, truncated sequences, missing scores, frame-mapping or config mismatches."""
    if d.get("error"):
        raise ValueError("cached_error")
    if d.get("video_id") != job["video_id"] or norm(d.get("word", "")) != job["word"]:
        raise ValueError("identity")
    if d.get("n_frames") != len(job["frames"]):
        raise ValueError("frame_count")
    if d.get("config") != {"recall_top_k": RECALL_TOP_K, "keep_top_k": KEEP_TOP_K}:
        raise ValueError("recall_config")
    ids, rles, scores = d.get("keep"), d.get("rles"), d.get("score_sums")
    if not isinstance(ids, list) or not isinstance(rles, dict) or not isinstance(scores, dict):
        raise ValueError("schema")
    if len(ids) > KEEP_TOP_K or len(set(ids)) != len(ids) or set(ids) != set(rles) or set(ids) != set(scores):
        raise ValueError("candidate_ids")
    from pycocotools import mask as cm

    for k in ids:
        if not math.isfinite(float(scores[k])) or len(rles[k]) != len(job["frames"]):
            raise ValueError("sequence_or_score")
        for r in rles[k]:
            if r is None:
                continue
            if r.get("size") != job["hw"]:
                raise ValueError("mask_resolution")
            mask = cm.decode(dict(r, counts=r["counts"].encode("ascii")))
            if list(mask.shape) != job["hw"]:
                raise ValueError("mask_shape")


def provenance_of(job) -> dict:
    return {"config": job["signature"], "frames": job["frames"], "dataset": job["dataset"], "split": "train"}


def compatible(d, job) -> bool:
    check_pool(d, job)
    return d.get("provenance") == provenance_of(job)


def plan(a) -> None:
    export = Path(a.export)
    if not (export / "COMPLETE").exists():
        raise ValueError(f"Ground export incomplete ({export}/COMPLETE missing)")
    out = Path(a.out)
    sig = config(a.checkpoint)
    from PIL import Image

    jobs, stats = [], {}
    for name in VERIFY_SETS:
        ds = TrainSet(name, a.video_datas)
        recs = json.loads((export / name / "categories.json").read_text())["records"]
        expected = {(v, e) for v, e, _ in ds.expressions()}
        keys = [(r["video_id"], str(r["exp_id"])) for r in recs]
        if len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError(f"{name}: incomplete or duplicate Ground words")
        groups = {}
        for r in recs:
            if r.get("status") != "ok" or not norm(r.get("pred_category", "")):
                raise ValueError(f"invalid Ground word: {r['video_id']}/{r['exp_id']}")
            if (
                r["expression"].strip()
                != ds.videos[r["video_id"]]["expressions"][str(r["exp_id"])]["exp"].strip()
            ):
                raise ValueError(f"expression mismatch: {r['video_id']}/{r['exp_id']}")
            groups.setdefault((r["video_id"], norm(r["pred_category"])), []).append(str(r["exp_id"]))
        for (vid, word), eids in sorted(groups.items()):
            if ds.check_frames(vid):
                raise ValueError(f"{name}/{vid}: frame mismatch")
            with Image.open(ds.frame_paths(vid)[0]) as im:
                hw = [im.height, im.width]
            job = dict(
                dataset=name,
                video_id=vid,
                word=word,
                expression_ids=eids,
                frames=ds.frames(vid),
                hw=hw,
                video_dir=str(ds.root / "JPEGImages" / vid),
                signature=sig,
            )
            job["key"] = stable({k: job[k] for k in ["dataset", "video_id", "word", "frames", "signature"]})
            job["target"] = str((out / "pools" / name / (job["key"] + ".json.gz")).resolve())
            jobs.append(job)
        stats[name] = {"expressions": len(recs), "unique_video_words": len(groups)}
    atomic(
        out / "plan.json", {"jobs": jobs, "datasets": stats, "checkpoint": str(Path(a.checkpoint).resolve())}
    )
    print(json.dumps(stats, indent=2))


def build(a) -> None:
    import fcntl

    from grv_sam3.data.gt import encode, list_stems
    from grv_sam3.recall.concept_recall import DMSRecaller

    out = Path(a.out)
    manifest = json.loads((out / "plan.json").read_text())
    if not 0 <= a.shard < a.shards:
        raise ValueError("invalid shard")
    lock = (out / f"build_{a.shard}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    current = config(manifest["checkpoint"])
    jobs = [j for j in manifest["jobs"] if int(j["key"], 16) % a.shards == a.shard]
    if a.limit:
        jobs = jobs[: a.limit]
    recaller = None
    for i, j in enumerate(jobs, 1):
        started = time.monotonic()
        if current != j["signature"]:
            raise ValueError("code or SAM3 weights changed since planning: run `plan` again")
        if list_stems(j["video_dir"]) != j["frames"]:
            raise ValueError(f"video changed after planning: {j['video_dir']}")
        dst = Path(j["target"])
        if dst.exists():
            if not compatible(read_pool(dst), j):
                raise ValueError(f"existing pool is incompatible: {dst}")
            print(f"[{i}/{len(jobs)}] existing {j['dataset']}/{j['video_id']} {j['word']}", flush=True)
            continue
        if recaller is None:
            recaller = DMSRecaller(manifest["checkpoint"])
        masks, scores = recaller(j["video_dir"], j["word"], RECALL_TOP_K, KEEP_TOP_K)
        if any(t < 0 or t >= len(j["frames"]) for t in masks):
            raise ValueError("SAM3 frame index out of bounds")
        ids = sorted(scores, key=lambda k: (-scores[k], k))[:KEEP_TOP_K]
        d = dict(
            video_id=j["video_id"],
            word=j["word"],
            n_frames=len(j["frames"]),
            keep=[str(k) for k in ids],
            rles={str(k): [encode(masks.get(t, {}).get(k)) for t in range(len(j["frames"]))] for k in ids},
            score_sums={str(k): float(scores[k]) for k in ids},
            error=None,
            config={"recall_top_k": RECALL_TOP_K, "keep_top_k": KEEP_TOP_K},
            provenance=provenance_of(j),
        )
        check_pool(d, j)
        write_pool(dst, d)
        print(
            f"[{i}/{len(jobs)}] {j['dataset']}/{j['video_id']} {j['word']} candidates={len(d['keep'])} "
            f"seconds={time.monotonic() - started:.1f}",
            flush=True,
        )


def index(a) -> None:
    out = Path(a.out)
    m = json.loads((out / "plan.json").read_text())
    records = []
    for j in m["jobs"]:
        p = Path(j["target"])
        if not p.exists() or not compatible(read_pool(p), j):
            raise ValueError(f"pool missing or invalid: {p}")
        checksum = digest(p)
        records.extend(
            dict(
                dataset=j["dataset"],
                video_id=j["video_id"],
                exp_id=e,
                word=j["word"],
                pool=str(p),
                sha256=checksum,
            )
            for e in j["expression_ids"]
        )
    atomic(out / "expression_index.json", records)
    atomic(out / "summary.json", {"text_pools": len(m["jobs"]), "expressions": len(records)})
    (out / "COMPLETE").write_text("all text pools validated\n")
    print(f"validated {len(m['jobs'])} text pools -> {len(records)} expressions")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["plan", "build", "index"])
    p.add_argument("--export", default=str(WORK_DIR / "ground_export" / "full"))
    p.add_argument("--out", default=str(WORK_DIR / "text_pools"))
    p.add_argument(
        "--checkpoint", default=os.environ.get("SAM3_CKPT", str(PRETRAINED_DIR / "sam3" / "sam3.pt"))
    )
    p.add_argument("--video-datas", default=os.environ.get("VD", str(REPO_ROOT / "data" / "video_datas")))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    {"plan": plan, "build": build, "index": index}[a.stage](a)


if __name__ == "__main__":
    main()
