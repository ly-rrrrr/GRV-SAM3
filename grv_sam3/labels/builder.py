"""Ground training records: frame selection, target / negative / ignored masks of one expression.

A record holds M frames of the target's visible span (copy 0: evenly spaced; copy k > 0: one uniform
draw in each of M equal bins), the union mask of the target(s) on those frames, the masks of other
objects with a different category (negatives) and with the same category (ignored), and up to
`max_absent` frames where the target is not visible.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from grv_sam3.data.gt import TrainSet, decode, encode


def even(n: int, k: int) -> List[int]:
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)}) if k > 1 else [n // 2]


def jittered(n: int, k: int, rng: random.Random) -> List[int]:
    """k positions out of n: one uniform draw inside each of k equal bins."""
    if n <= k:
        return list(range(n))
    edges = np.linspace(0, n, k + 1)
    return sorted({min(n - 1, int(rng.uniform(edges[i], edges[i + 1]))) for i in range(k)})


def merge(rles: List[Optional[dict]]) -> Optional[dict]:
    ms = [m for m in (decode(r) for r in rles if r) if m is not None]
    if not ms:
        return None
    return encode(np.logical_or.reduce(ms))


def area(rle: Optional[dict]) -> int:
    if not rle:
        return 0
    from pycocotools import mask as cm

    return int(cm.area(dict(rle, counts=rle["counts"].encode("ascii"))))


def load_api_categories(path: Path) -> Dict[tuple, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    recs = payload.get("records", payload) if isinstance(payload, dict) else payload
    out = {}
    for r in recs:
        if (
            isinstance(r, dict)
            and r.get("video_id") is not None
            and r.get("exp_id") is not None
            and r.get("category")
        ):
            out[(str(r["video_id"]), str(int(r["exp_id"])))] = r
    return out


class Builder:
    def __init__(self, a, norm):
        self.a, self.norm = a, norm
        self.stats = defaultdict(Counter)
        self.png_ious: List[float] = []
        self.ds: Dict[str, TrainSet] = {}
        self._png_vid, self._pngs = None, {}

    def png(self, b: dict, f: int):
        """PNG of frame position f, cached for the current video only (records are grouped by video)."""
        key = (b["dataset"], b["video_id"])
        if key != self._png_vid:
            self._png_vid, self._pngs = key, {}
        if f not in self._pngs:
            self._pngs[f] = self.ds[b["dataset"]].png(b["video_id"], b["_frames"][f])
        return self._pngs[f]

    # ------------------------------------------------------------ per dataset: base expressions
    # ------------------------------------------------------------ one materialised copy
    def others_rle(self, b: dict, ids: List[int], f: int) -> Optional[dict]:
        if not ids:
            return None
        if b["dataset"] == "refytvos":
            p = self.png(b, f)
            return encode(np.isin(p, ids)) if p is not None else None
        return merge([b["_obj_rles"][o][f] for o in ids if f < len(b["_obj_rles"][o])])

    def record(self, b: dict, k: int, used: Optional[set] = None) -> dict:
        """Copy k of an expression. Copies k>0 redraw (up to 20 times) to avoid frame sets already used."""
        vis = b["_visible"]
        rng = random.Random(f"{b['dataset']}|{b['video_id']}|{b['exp_id']}|{k}|{self.a.seed}")
        if k == 0:
            pos = even(len(vis), self.a.frames)
        else:
            for _ in range(20):
                pos = jittered(len(vis), self.a.frames, rng)
                if used is None or tuple(pos) not in used:
                    break
        if used is not None:
            used.add(tuple(pos))
        sel = [vis[i] for i in pos]
        mask_rles = [b["_union"][f] for f in sel]
        if b["dataset"] == "refytvos" and k == 0:
            tgt = int(b["obj_id"])
            for f, r in zip(sel, mask_rles):
                p = self.png(b, f)
                m = decode(r)
                if p is not None and m is not None and m.shape == p.shape:
                    q = p == tgt
                    self.png_ious.append(
                        float((m.astype(bool) & q).sum()) / max(float((m.astype(bool) | q).sum()), 1.0)
                    )
        absent_pool = [f for f in range(b["_T"]) if b["_union"][f] is None]
        absent = []
        for i in even(len(absent_pool), self.a.max_absent):
            f = absent_pool[i]
            absent.append(
                {
                    "frame_index": f,
                    "frame_path": b["_paths"][f],
                    "neg_rle": self.others_rle(b, b["_neg"], f),
                    "ign_rle": self.others_rle(b, b["_ign"], f),
                }
            )
        return {
            "sample_id": f"{b['dataset']}:{b['video_id']}:{b['exp_id']}:r{k}",
            "dataset": b["dataset"],
            "video_id": b["video_id"],
            "exp_id": b["exp_id"],
            "obj_id": b["obj_id"],
            "expression": b["expression"],
            "category": b["category"],
            "target_group": b["target_group"],
            "frames": [b["_frames"][f] for f in sel],
            "frame_paths": [b["_paths"][f] for f in sel],
            "mask_rles": mask_rles,
            "mask_frame_indices": sel,
            "mask_areas": [area(r) for r in mask_rles],
            "neg_rles": [self.others_rle(b, b["_neg"], f) for f in sel],
            "ign_rles": [self.others_rle(b, b["_ign"], f) for f in sel],
            "absent_frames": absent,
            "repeat_k": k,
        }


def write_jsonl(p: Path, recs: List[dict]):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
