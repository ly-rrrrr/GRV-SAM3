#!/usr/bin/env python3
"""Verifier training config, written from the caches that grv_sam3.pools.verify_cache produced.

* One mixed dataset over the four train caches; Sa2VA-style repeats are applied per video
  (grv_sam3.verify.video_sampling), with five expression draws per visit.
* Per-domain supervision: MeViS positives J >= 0.2, negatives J < 0.05 (threshold policy, hard negatives
  0.15 / mean); other domains 0.5 / 0.1, every non-positive candidate is a negative, hard negatives 0.3 / max.
* listwise_max_candidates = the largest pool in the caches, so no candidate is dropped.
* Model / optimiser blocks come from configs/verify/train.yaml (F = 4 frames, fresh LoRA on Qwen3-VL-4B-Instruct).

  python -m grv_sam3.pools.verify_config [--cache work/verify/cache] [--out work/verify/train.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from grv_sam3.paths import CONFIG_DIR, WORK_DIR
from grv_sam3.verify.mixing import SA2VA_R

BASE = {
    "mevis": "configs/verify/base_mevis.yaml",
    "davis17": "configs/verify/base_davis17.yaml",
    "refytvos": "configs/verify/base_refytvos.yaml",
    "revos": "configs/verify/base_revos.yaml",
}
RECIPE = CONFIG_DIR / "verify" / "train.yaml"


def scan(root: Path):
    vids, n, pool = set(), 0, 0
    for m in root.rglob("meta.json"):
        meta = json.loads(m.read_text(encoding="utf-8"))
        vids.add(meta["video_id"])
        n += 1
        pool = max(pool, len(meta.get("obj_ids") or []))
    return len(vids), n, pool


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--cache", default=str(WORK_DIR / "verify" / "cache"), help="dir with <dataset>/train_root/train/..."
    )
    ap.add_argument("--datasets", default="mevis,davis17,refytvos,revos")
    ap.add_argument("--out", default=str(WORK_DIR / "verify" / "train.yaml"))
    ap.add_argument("--output-dir", default="", help="checkpoint dir (default: next to --out)")
    ap.add_argument("--grad-accum", type=int, default=1, help="per GPU; effective batch = GPUs x this")
    ap.add_argument("--lr", type=float, default=0.0, help="0 = the value in configs/verify/train.yaml")
    ap.add_argument("--hard-neg-weight", type=float, default=0.3)
    ap.add_argument("--save-every", type=int, default=1000, help="optimizer steps")
    ap.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N samples per GPU")
    a = ap.parse_args(argv)

    cache, out = Path(a.cache).resolve(), Path(a.out).resolve()
    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    counts, pools, roots = {}, {}, {}
    for d in a.datasets.split(","):
        r = cache / d / "train_root"
        v, e, p = scan(r / "train")
        if not e:
            raise SystemExit(f"no cached samples under {r}/train; build the {d} cache first")
        counts[d], pools[d], roots[d] = (v, e), p, str(r)
    rep = {
        d: dict(videos=v, expressions=e, r=SA2VA_R[d], samples=v * SA2VA_R[d] * 5)
        for d, (v, e) in counts.items()
    }
    model = dict(recipe["model"])
    model.update(
        listwise_force_pos=True,
        listwise_neg_policy="threshold",
        hard_neg_weight=a.hard_neg_weight,
        hard_neg_margin=0.1,
        hard_neg_pos_strategy="max",
        device_map=None,
    )
    train = dict(recipe["train"])
    train.update(
        output_dir=a.output_dir or str(out.parent / "ckpt"),
        grad_accum=a.grad_accum,
        save_every=a.save_every,
        save_merged=False,
        num_workers=0,
        epochs=1,
        max_steps=a.max_steps,
    )
    if a.lr:
        train["lr"] = a.lr
    per_ds = []
    for d in counts:
        per_ds.append(
            {
                "name": d,
                "base_config": BASE[d],
                "offline_cache_root": roots[d],
                "repeats": 1,
                "pos_iou": 0.5,
                "neg_iou": 0.1,
                "listwise_neg_policy": "threshold",
                "hard_neg_weight": a.hard_neg_weight,
                "hard_neg_margin": 0.1,
                "hard_neg_pos_strategy": "max",
            }
        )
    for entry in per_ds:
        me = entry["name"] == "mevis"
        entry.update(
            pos_iou=0.2 if me else 0.5,
            neg_iou=0.05 if me else 0.1,
            listwise_neg_policy="threshold" if me else "all",
            hard_neg_weight=0.15 if me else 0.3,
            hard_neg_pos_strategy="mean" if me else "max",
        )
    data = {
        "split": "train",
        "num_frames": 4,
        "pos_iou": 0.5,
        "neg_iou": 0.1,
        "listwise_max_candidates": max(64, max(pools.values())),
        "max_videos": None,
        "max_expressions": None,
        "datasets": per_ds,
    }
    cfg = {
        "base_config": BASE["mevis"],
        "seed": 42,
        "model": model,
        "train": train,
        "data": data,
        "debug": {"enable": False},
        "video_sampling": {"expressions_per_visit": 5, "repeats": {d: SA2VA_R[d] for d in counts}},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# written by grv_sam3.pools.verify_config\n"
        + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    total = sum(r["samples"] for r in rep.values())
    (out.with_suffix(".summary.json")).write_text(
        json.dumps({"repeats": rep, "max_pool": pools, "samples_per_epoch": total}, indent=2),
        encoding="utf-8",
    )
    for d, r in rep.items():
        print(
            f"[verify-cfg] {d}: videos {r['videos']} expressions {r['expressions']} -> repeats {r['r']} "
            f"({r['samples']} samples), max pool {pools[d]}"
        )
    print(f"[verify-cfg] {total} samples per epoch -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
