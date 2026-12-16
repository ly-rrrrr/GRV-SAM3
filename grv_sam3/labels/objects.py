"""ReVOS train data access for object-level labelling: object (anno_id) GT tubes, frame choice, rendered views."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

RED = (255, 32, 32)


def decode(rle):
    from pycocotools import mask as mu

    if not rle:
        return None
    r = dict(rle)
    if isinstance(r.get("counts"), str):
        r["counts"] = r["counts"].encode("ascii")
    m = mu.decode(r)
    return (m.any(2) if m.ndim == 3 else m).astype(bool)


class ReVOSTrain:
    def __init__(self, root: str, meta_file: str = "meta_expressions_train_.json", mask_dict: str = ""):
        self.root = Path(root)
        mp = Path(meta_file)
        mp = mp if mp.is_absolute() else self.root / mp
        self.videos = json.loads(mp.read_text(encoding="utf-8"))["videos"]
        self.masks = json.loads(Path(mask_dict or self.root / "mask_dict.json").read_text(encoding="utf-8"))

    def frames(self, vid) -> List[str]:
        return [str(x) for x in self.videos[vid]["frames"]]

    def obj_masks(self, aid) -> List:
        """Per meta-frame RLE list of one annotated object (anno_id)."""
        return self.masks.get(str(aid), [])

    def visible(self, aid) -> bool:
        """Any annotated frame with a non-empty mask (RLE area, no decoding)."""
        from pycocotools import mask as mu

        for rle in self.obj_masks(aid):
            if rle:
                r = dict(rle)
                if isinstance(r.get("counts"), str):
                    r["counts"] = r["counts"].encode("ascii")
                if mu.area(r) > 0:
                    return True
        return False

    def obj_areas(self, vid, aid) -> Dict[int, int]:
        """{meta frame index: mask area} from the RLE alone (no decoding, cheap for long / high-res videos)."""
        from pycocotools import mask as mu

        out = {}
        for j, rle in enumerate(self.obj_masks(aid)[: len(self.frames(vid))]):
            if rle:
                r = dict(rle)
                if isinstance(r.get("counts"), str):
                    r["counts"] = r["counts"].encode("ascii")
                out[j] = int(mu.area(r))
        return out

    def obj_mask(self, aid, j) -> np.ndarray:
        return decode(self.obj_masks(aid)[j])

    def obj_tube(self, vid, aid) -> Dict[int, np.ndarray]:
        """{meta frame index: bool mask}; frames without annotation are absent."""
        out = {}
        for j, rle in enumerate(self.obj_masks(aid)[: len(self.frames(vid))]):
            m = decode(rle)
            if m is not None:
                out[j] = m
        return out

    def image(self, vid, j) -> Image.Image:
        return Image.open(self.root / vid / f"{self.frames(vid)[j]}.jpg").convert("RGB")


def _area(v) -> int:
    return int(v) if np.isscalar(v) else int(np.asarray(v).sum())


def pick_frames(tube, k: int) -> List[int]:
    """k frames evenly spaced over the frames where the object is visible (first and last visible included).
    tube: {frame: mask} or {frame: area}."""
    vis = sorted(j for j, m in tube.items() if _area(m) > 0)
    if len(vis) <= k:
        return vis
    return (
        sorted({vis[round(i * (len(vis) - 1) / (k - 1))] for i in range(k)})
        if k > 1
        else [vis[len(vis) // 2]]
    )


def draw_outline(img: Image.Image, mask: np.ndarray, width: int) -> Image.Image:
    import cv2

    a = np.array(img)
    m = mask.astype(np.uint8)
    if m.shape != a.shape[:2]:
        m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(a, cs, -1, RED, max(2, width))
    return Image.fromarray(a)


def fit(img: Image.Image, max_edge: int) -> Image.Image:
    """max_edge <= 0: keep the original resolution."""
    if max_edge > 0 and max(img.size) > max_edge:
        s = max_edge / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    return img


def crop_view(
    img: Image.Image, mask: np.ndarray, out_edge: int, pad: float = 0.5, min_side: int = 48
) -> Image.Image:
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    w, h = max(x1 - x0, min_side), max(y1 - y0, min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    W, H = img.size
    box = (
        int(max(0, cx - w * (0.5 + pad))),
        int(max(0, cy - h * (0.5 + pad))),
        int(min(W, cx + w * (0.5 + pad))),
        int(min(H, cy + h * (0.5 + pad))),
    )
    c = img.crop(box)
    m = mask[box[1] : box[3], box[0] : box[2]]
    sc = max(1.0, out_edge / max(c.size))  # original pixels; only small targets are enlarged to out_edge
    size = (max(1, round(c.width * sc)), max(1, round(c.height * sc)))
    c = c.resize(size, Image.LANCZOS)  # upscale first, then a thin outline at display resolution
    m = np.array(Image.fromarray(m.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127
    return draw_outline(c, m, 2)


def crop_frames(tube, fr, n_crop: int, mode: str = "segment"):
    """Frames for the close-ups.
    segment: split the visible frames into n_crop equal consecutive parts, take the largest-mask frame of each part
             (spread over time like the full frames, but skips tiny entering/leaving frames);
    ends:    first and last of the full frames fr (then the middle ones if n_crop > 2);
    largest: the n_crop largest-mask frames overall (may be neighbouring, near-duplicate frames)."""
    vis = sorted(j for j, m in tube.items() if _area(m) > 0)
    if n_crop <= 0 or not vis:
        return []
    area = lambda j: _area(tube[j])
    if mode == "largest":
        return sorted(sorted(vis, key=lambda j: -area(j))[:n_crop])
    if mode == "ends":
        order = [fr[0], fr[-1]] + list(fr[1:-1])
        return sorted(dict.fromkeys(order[:n_crop]))
    n = min(n_crop, len(vis))
    parts = [vis[i * len(vis) // n : (i + 1) * len(vis) // n] for i in range(n)]
    return [max(p, key=area) for p in parts if p]


def object_views(
    ds: ReVOSTrain,
    vid,
    aid,
    n_full: int,
    n_crop: int,
    full_edge: int,
    crop_edge: int,
    crop_pick: str = "segment",
):
    """[(label, PIL image)] : n_full outlined full frames (evenly spaced over the visible span, original resolution unless
    full_edge > 0) + n_crop crops around the target (frames chosen by crop_frames)."""
    areas = ds.obj_areas(vid, aid)  # choose frames from RLE areas; decode only the chosen frames
    fr = pick_frames(areas, n_full)
    if not fr:
        raise ValueError(f"object {aid} has no visible mask")
    views = []
    for j in fr:
        img = ds.image(vid, j)
        views.append(
            (
                f"frame {j}",
                fit(draw_outline(img, ds.obj_mask(aid, j), max(3, min(img.size) // 160)), full_edge),
            )
        )
    for j in crop_frames(areas, fr, n_crop, crop_pick):
        views.append((f"close-up of frame {j}", crop_view(ds.image(vid, j), ds.obj_mask(aid, j), crop_edge)))
    return views, fr


def data_url(img: Image.Image) -> str:
    b = io.BytesIO()
    img.save(b, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode("ascii")
