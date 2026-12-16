"""Ground outputs (word + response map) on every training expression of the four datasets.

No GT is read. The checkpoint is GROUND_CKPT, or else the checkpoint of GROUND_RUN with the lowest
held-out monitor loss. Resumable per expression; one model per worker.

  python -m grv_sam3.pools.export_ground plan
  python -m grv_sam3.pools.export_ground worker --part 0 --parts 2 [--limit 2]
  python -m grv_sam3.pools.export_ground collect --parts 2 [--limit 2]
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image
from grv_sam3.ground.common import sample_frame_indices
from grv_sam3.data.gt import TrainSet, VERIFY_SETS
from grv_sam3.ground.model import CONFIG_FILE, HEADS_FILE, LORA_DIR
from grv_sam3.paths import PRETRAINED_DIR, REPO_ROOT, WORK_DIR

VIDEO_DATAS = os.environ.get("VD", str(REPO_ROOT / "data" / "video_datas"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def valid_heat(path, rec):
    try:
        with np.load(path, allow_pickle=False) as z:
            n = int(np.sum(np.prod(z["image_grid_thw"], axis=1)) // int(z["merge"]) ** 2)
            return (
                z["responses"].shape == (1, n)
                and np.isfinite(z["responses"]).all()
                and np.all((z["responses"] >= 0) & (z["responses"] <= 1))
                and z["frame_indices"].tolist() == rec["frame_indices"]
                and z["frame_stems"].tolist() == rec["frames"]
                and str(z["expression"]) == rec["expression"]
            )
    except (OSError, ValueError, KeyError):
        return False


def plan(out):
    rows = []
    for name in VERIFY_SETS:
        ds = TrainSet(name, VIDEO_DATAS)
        count = 0
        for vid in sorted(ds.videos):
            error = ds.check_frames(vid)
            if error:
                raise ValueError(f"{name}/{vid}: {error}")
            frames, paths = ds.frames(vid), ds.frame_paths(vid)
            if not frames:
                raise ValueError(f"Empty video {name}/{vid}")
            idx = sample_frame_indices(len(frames), 3)
            for eid, e in sorted(ds.videos[vid]["expressions"].items()):
                expr = e["exp"].strip()
                if not expr:
                    raise ValueError(f"Empty expression {name}/{vid}/{eid}")
                rows.append(
                    dict(
                        dataset=name,
                        sample_id=f"{name}:{vid}:{eid}",
                        video_id=vid,
                        exp_id=str(eid),
                        expression=expr,
                        frames=[frames[i] for i in idx],
                        frame_indices=idx,
                        frame_paths=[paths[i] for i in idx],
                    )
                )
                count += 1
        print(f"[plan] {name}: {count}", flush=True)
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != rows:
        raise ValueError("Existing frozen manifest differs")
    atomic_json(manifest, rows)
    # GROUND_CKPT = a checkpoint dir; otherwise the checkpoint with the lowest monitor eval loss in GROUND_RUN.
    run = Path(os.environ.get("GROUND_RUN", WORK_DIR / "ground" / "ckpt"))
    if os.environ.get("GROUND_CKPT"):
        ckpt, best = Path(os.environ["GROUND_CKPT"]), {"eval_loss": None}
    else:
        metrics = [
            json.loads(l.split("[ground] ", 1)[1])
            for l in (run / "metrics.log").read_text().splitlines()
            if "[ground] {" in l
        ]
        best = min((r for r in metrics if "eval_loss" in r), key=lambda r: r["eval_loss"])
        ckpt = run / f"checkpoint-{best['step']}"
    files = [
        ckpt / HEADS_FILE,
        ckpt / CONFIG_FILE,
        ckpt / LORA_DIR / "adapter_model.safetensors",
        ckpt / LORA_DIR / "adapter_config.json",
    ]
    provenance = dict(
        checkpoint=str(ckpt),
        eval_loss=best["eval_loss"],
        selection="GROUND_CKPT" if os.environ.get("GROUND_CKPT") else "lowest held-out monitor loss",
        sha256={str(p): sha(p) for p in files},
        manifest_sha256=sha(manifest),
    )
    if (out / "provenance.json").exists() and json.loads((out / "provenance.json").read_text()) != provenance:
        raise ValueError("Existing checkpoint provenance differs")
    atomic_json(out / "provenance.json", provenance)
    print(f"[plan] total={len(rows)} checkpoint={ckpt.name}", flush=True)


def assigned(rows, part, parts, limit):
    result = [r for r in rows if int(hashlib.sha256(r["sample_id"].encode()).hexdigest(), 16) % parts == part]
    if limit:
        result = [r for name in VERIFY_SETS for r in [x for x in result if x["dataset"] == name][:limit]]
    return result


def worker(out, part, parts, limit):
    import fcntl
    import torch
    from grv_sam3.ground.predict import predict_one
    from grv_sam3.ground.model import load_for_inference, base_model_of

    source = json.loads((out / "provenance.json").read_text())
    if sha(out / "manifest.json") != source["manifest_sha256"]:
        raise ValueError("Manifest changed")
    for p, h in source["sha256"].items():
        if sha(p) != h:
            raise ValueError("Checkpoint changed")
    dest = out / ("smoke" if limit else "full")
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest / f"worker{part}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rows = assigned(json.loads((out / "manifest.json").read_text()), part, parts, limit)
    proc, model = load_for_inference(
        os.environ.get("BASE_MODEL", str(PRETRAINED_DIR / "Qwen3-VL-4B-Instruct")),
        source["checkpoint"],
        torch.bfloat16,
        "",
        "cuda",
    )
    merge = int(base_model_of(model.qwen).model.visual.spatial_merge_size)
    start = time.time()
    for i, rec in enumerate(rows, 1):
        base = dest / rec["dataset"]
        hp = base / "npz" / rec["video_id"] / f"{rec['exp_id']}.npz"
        rp = base / "records" / rec["video_id"] / f"{rec['exp_id']}.json"
        if rp.exists():
            old = json.loads(rp.read_text())
            if (
                all(old.get(k) == v for k, v in rec.items())
                and old.get("status") == "ok"
                and valid_heat(hp, rec)
            ):
                continue
        pred, raw, heat, grid = predict_one(proc, model, rec, 32, 0, str(WORK_DIR / "frame_cache"))
        # Preserve missing/invalid words explicitly; never substitute GT or arbitrary labels.
        pred = pred.strip()
        ok = (
            bool(pred)
            and pred.lower() not in {"none", "null", "unknown", "n/a"}
            and len(pred.split()) <= 12
            and not any(c in pred for c in "{}\n")
        )
        hp.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(rec["frame_paths"][0]) as im:
            hw = [im.height, im.width]
        tmp = hp.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                responses=heat[None],
                image_grid_thw=grid,
                merge=np.array(merge),
                frame_indices=rec["frame_indices"],
                frame_stems=rec["frames"],
                orig_hw=hw,
                expression=np.array(rec["expression"]),
            )
        tmp.replace(hp)
        if not valid_heat(hp, rec):
            raise ValueError(f"Invalid heatmap {hp}")
        atomic_json(
            rp, dict(rec, pred_category=pred, raw_response=raw, status="ok" if ok else "invalid_category")
        )
        print(
            f'[{i}/{len(rows)}] {rec["sample_id"]} pred={pred!r} status={"ok" if ok else "invalid"} elapsed={time.time()-start:.0f}s',
            flush=True,
        )
    atomic_json(dest / f"worker{part}_COMPLETE.json", dict(records=len(rows), part=part, parts=parts))


def collect(out, parts, limit):
    dest = out / ("smoke" if limit else "full")
    allrows = json.loads((out / "manifest.json").read_text())
    rows = [r for p in range(parts) for r in assigned(allrows, p, parts, limit)]
    for p in range(parts):
        if not (dest / f"worker{p}_COMPLETE.json").exists():
            raise ValueError("Worker incomplete")
    summary = {}
    for name in VERIFY_SETS:
        records = []
        for rec in [r for r in rows if r["dataset"] == name]:
            base = dest / name
            hp = base / "npz" / rec["video_id"] / f"{rec['exp_id']}.npz"
            r = json.loads((base / "records" / rec["video_id"] / f"{rec['exp_id']}.json").read_text())
            if not all(r.get(k) == v for k, v in rec.items()) or not valid_heat(hp, rec):
                raise ValueError("Output mismatch")
            records.append(r)
        summary[name] = dict(total=len(records), valid=sum(r["status"] == "ok" for r in records))
        atomic_json(dest / name / "categories.json", dict(summary=summary[name], records=records))
    atomic_json(dest / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    if any(s["total"] != s["valid"] for s in summary.values()):
        raise ValueError("Invalid categories retained for review; downstream blocked, no automatic fallback")
    (dest / "COMPLETE").write_text("All expected words and heatmaps validated\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["plan", "worker", "collect"])
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    out = WORK_DIR / "ground_export"
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "plan":
        plan(out)
    elif a.stage == "worker":
        worker(out, a.part, a.parts, a.limit)
    else:
        collect(out, a.parts, a.limit)
