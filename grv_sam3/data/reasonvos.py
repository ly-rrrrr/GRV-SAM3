"""ReasonVOS (VideoLISA, NeurIPS 2024) layout, read-only.

Official layout (VideoLISA benchmark_check.py / evaluation/reason_vos/*):

    ReasonVOS/
      meta_expressions.json   {"videos": {vid: {"source", "frames", "expressions": [
                                  {"obj_id", "exp_id", "exp_text", "is_sent"}, ...]}}}
      JPEGImages/<vid>/<frame>.jpg
      Annotations/<source>_<vid>_<obj_id>/<frame>.png     one binary mask per (video, object)

The official evaluator walks every expression, builds vid_key = f"{source}_{vid}_{obj_id}", reads the
GT PNGs of Annotations/<vid_key>/ (sorted listdir, *.png) and the prediction
<pred_path>/<vid_key>/<exp_id>/<same frame name>.png, and averages J and F over those GT frames.

`expressions` is a LIST and exp_id is not unique inside a video (different objects reuse it). This
module gives every expression a unique id inside its video = its position in that list ("0", "1", ...),
which is what the runner, Ground and the response maps use, and keeps the official
(vid_key, exp_id) for writing predictions and for evaluation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

JPG = {".jpg", ".jpeg"}


def load_official(root: str | Path) -> Dict:
    return json.loads((Path(root) / "meta_expressions.json").read_text(encoding="utf-8"))["videos"]


def vid_key(source: str, vid: str, obj_id) -> str:
    """Exactly the official f"{src_dataset}_{vid_name}_{obj_id}"."""
    return f"{source}_{vid}_{obj_id}"


def sorted_stems(video_dir: str | Path) -> Optional[List[str]]:
    """JPEG stems in SAM3's order (grv_sam3.recall.utils.list_frames: int sort, else string sort)."""
    d = Path(video_dir)
    if not d.is_dir():
        return None
    names = [p for p in os.listdir(d) if os.path.splitext(p)[-1].lower() in JPG]
    try:
        names.sort(key=lambda p: int(os.path.splitext(p)[0]))
    except ValueError:
        names.sort()
    return [os.path.splitext(p)[0] for p in names]


def gt_frames(root: str | Path, key: str) -> Optional[List[str]]:
    """Frames the official evaluator scores: sorted(os.listdir(Annotations/<vid_key>)) ending with png."""
    d = Path(root) / "Annotations" / key
    if not d.is_dir():
        return None
    return [os.path.splitext(x)[0] for x in sorted(os.listdir(d)) if str(x).endswith("png")]


def normalize(root: str | Path) -> Dict:
    """Official meta -> runner meta (videos[vid]["expressions"] is a dict, text under "exp").

    frames = all JPEG stems in SAM3 order (VideoLISA also predicts every JPEG); per expression we keep
    the official obj_id / exp_id / is_sent / source and the official output key."""
    root = Path(root)
    out = {}
    for vid, v in load_official(root).items():
        stems = sorted_stems(root / "JPEGImages" / vid) or []
        exps = {}
        for i, e in enumerate(v["expressions"]):
            exps[str(i)] = {
                "exp": str(e["exp_text"]).strip(),
                "obj_id": e["obj_id"],
                "exp_id": str(e["exp_id"]),
                "is_sent": bool(e.get("is_sent", False)),
                "source": v["source"],
                "anno_id": vid_key(v["source"], vid, e["obj_id"]),
            }
        out[vid] = {
            "source": v["source"],
            "frames": stems,
            "meta_frames": [str(f) for f in v.get("frames", [])],
            "expressions": exps,
        }
    return {"videos": out}


def check(root: str | Path) -> Tuple[List[str], List[str], Dict]:
    """Fail-closed sanity check of a downloaded copy. Returns (errors, warnings, stats)."""
    root = Path(root)
    errors: List[str] = []
    warns: List[str] = []
    stats: Dict = {
        "videos": 0,
        "expressions": 0,
        "sources": {},
        "is_sent": {"sentence": 0, "phrase": 0},
        "gt_frames": 0,
        "max_frames": 0,
        "frames_ne_meta": 0,
        "gt_subset_frames": 0,
    }
    meta_p = root / "meta_expressions.json"
    if not meta_p.is_file():
        return [f"missing {meta_p}"], [], stats
    videos = load_official(root)
    stats["videos"] = len(videos)
    seen: Dict[Tuple[str, str], str] = {}
    size_checked = set()
    for vid, v in sorted(videos.items()):
        src = v.get("source")
        stats["sources"][src] = stats["sources"].get(src, 0) + 1
        stems = sorted_stems(root / "JPEGImages" / vid)
        if stems is None:
            errors.append(f"{vid}: JPEGImages/{vid} missing")
            continue
        if not stems:
            errors.append(f"{vid}: no JPEG frames")
            continue
        stats["max_frames"] = max(stats["max_frames"], len(stems))
        if any(not (root / "JPEGImages" / vid / f"{x}.jpg").is_file() for x in stems[:1] + stems[-1:]):
            errors.append(f"{vid}: frames are not <stem>.jpg (Ground reads <stem>.jpg)")
        if sorted(str(f) for f in v.get("frames", [])) != sorted(stems):
            stats["frames_ne_meta"] += 1
            if len(warns) < 50:
                warns.append(
                    f"{vid}: meta frames ({len(v.get('frames', []))}) != JPEG files ({len(stems)}); "
                    "predictions are written for every JPEG, as VideoLISA does"
                )
        for i, e in enumerate(v["expressions"]):
            stats["expressions"] += 1
            stats["is_sent"]["sentence" if e.get("is_sent") else "phrase"] += 1
            if not str(e.get("exp_text", "")).strip():
                errors.append(f"{vid}#{i}: empty exp_text")
            key = vid_key(src, vid, e["obj_id"])
            okey = (key, str(e["exp_id"]))
            if okey in seen:
                errors.append(
                    f"{vid}#{i}: official output path {key}/{e['exp_id']} also used by {seen[okey]}; "
                    "the official protocol cannot tell them apart"
                )
            seen[okey] = f"{vid}#{i}"
            gf = gt_frames(root, key)
            if gf is None:
                errors.append(f"{vid}#{i}: Annotations/{key} missing")
                continue
            if not gf:
                errors.append(f"{vid}#{i}: Annotations/{key} has no png")
                continue
            miss = sorted(set(gf) - set(stems))
            if miss:
                errors.append(f"{vid}#{i}: {len(miss)} GT frames have no JPEG (first {miss[0]})")
            if key not in size_checked:
                size_checked.add(key)
                stats["gt_frames"] += len(gf)
                stats["gt_subset_frames"] += int(len(gf) < len(stems))
                from PIL import Image

                with Image.open(root / "Annotations" / key / f"{gf[0]}.png") as g:
                    gs = g.size
                jp = next(
                    (
                        root / "JPEGImages" / vid / f"{gf[0]}{x}"
                        for x in (".jpg", ".jpeg", ".JPG", ".JPEG")
                        if (root / "JPEGImages" / vid / f"{gf[0]}{x}").is_file()
                    ),
                    None,
                )
                if jp is not None:
                    with Image.open(jp) as im:
                        if im.size != gs:
                            errors.append(f"{key}: GT size {gs} != frame size {im.size}")
    stats["objects"] = len(size_checked)
    return errors, warns, stats


class GT:
    """GT tube for the runner's --gt logging: {SAM3 position: bool mask} over the GT-annotated frames."""

    def __init__(self, root: str | Path, meta: Dict):
        self.root = Path(root)
        self.videos = meta["videos"]

    def __call__(self, video_id: str, eid, frames: List[str]) -> Dict[int, np.ndarray]:
        from PIL import Image

        key = self.videos[video_id]["expressions"][str(eid)]["anno_id"]
        pos = {s: i for i, s in enumerate(frames)}
        out = {}
        for stem in gt_frames(self.root, key) or []:
            if stem in pos:
                m = np.array(Image.open(self.root / "Annotations" / key / f"{stem}.png")) > 0
                out[pos[stem]] = m.any(axis=2) if m.ndim == 3 else m
        return out


def union_mask(fm: Dict, h: int, w: int) -> np.ndarray:
    """Union of the selected objects' masks in one frame -> uint8 0/255 (VideoLISA writes 0/255)."""
    out = np.zeros((h, w), dtype=bool)
    for m in (fm or {}).values():
        a = np.asarray(m)
        if a.ndim == 3 and a.shape[0] == 1:
            a = a[0]
        a = a > 0
        if a.shape != (h, w):
            from PIL import Image

            a = np.array(Image.fromarray(a.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)) > 127
        out |= a
    return out.astype(np.uint8) * 255


def pred_dir(out: Path, row: str, info: Dict) -> Path:
    """<out>/<row>/<vid_key>/<exp_id>/ : the official --pred_path layout."""
    return Path(out) / row / info["anno_id"] / str(info["exp_id"])
