"""Verifier training samples, read from the candidate cache written by grv_sam3.pools.verify_cache.

One sample is one expression with its whole candidate pool (listwise). Each candidate is shown on
``num_frames`` frames sampled evenly from the frames it covers. As at inference, a candidate is drawn as a
box when the expression names a colour and as a mask overlay otherwise.

Cache layout (per dataset):
  <offline_cache_root>/<split>/<video_id>/<exp_id>/meta.json
  <offline_cache_root>/<split>/<video_id>/<exp_id>/masks/obj_<id>/<frame>.png
"""

import glob
import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from grv_sam3.paths import REPO_ROOT
from grv_sam3.pipeline.core import contains_color_attribute


def _load_meta_expressions(split_root: str) -> Dict:
    split_root = os.path.abspath(split_root)
    data_root = os.path.dirname(split_root)
    split = os.path.basename(split_root)
    candidates = [
        os.path.join(split_root, "meta_expressions.json"),
        os.path.join(data_root, "meta_expressions", split, "meta_expressions.json"),
        os.path.join(data_root, "meta_expressions.json"),
    ]
    for meta_file in candidates:
        if os.path.exists(meta_file):
            with open(meta_file, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("meta_expressions.json not found. Tried: " + ", ".join(candidates))


def _list_frame_files(video_path: str) -> List[str]:
    frame_files = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
        frame_files.extend(glob.glob(os.path.join(video_path, ext)))
    frame_files.sort()
    return frame_files


def overlay_mask(frame: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    overlay_color = np.array([0, 220, 0], dtype=np.uint8)
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return frame
    out = frame.copy()
    out[mask_bool] = (out[mask_bool] * (1 - alpha) + overlay_color * alpha).astype(np.uint8)
    return out


def draw_bbox(
    frame: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int] = (255, 0, 0), thickness: int = 2
) -> np.ndarray:
    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return frame
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    out = frame.copy()
    cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
    return out


def sample_indices(indices: List[int], k: int) -> List[int]:
    if len(indices) <= k:
        return indices
    step = len(indices) / float(k)
    return [indices[int(i * step)] for i in range(k)]


class VerifyDataset(Dataset):
    """Listwise verifier samples of one dataset.

    base_cfg: the dataset's base config (configs/verify/base_<name>.yaml), for data_root / split.
    train_cfg: the dataset entry of the training config (data.datasets[i] merged with data.*).
    """

    def __init__(self, base_cfg: Dict, train_cfg: Dict) -> None:
        super().__init__()
        dataset_cfg = base_cfg["dataset"]
        data_root = dataset_cfg["data_root"]
        if not os.path.isabs(data_root):
            data_root = os.path.join(REPO_ROOT, data_root)
        self.split = str(train_cfg.get("split") or dataset_cfg["split"])
        self.split_root = os.path.join(data_root, self.split)
        self.dataset_name = str(
            train_cfg.get("dataset_name")
            or dataset_cfg.get("name")
            or os.path.basename(os.path.normpath(data_root))
        )

        self.num_frames = int(train_cfg.get("num_frames", base_cfg["pipeline"]["num_tube_frames"]))
        self.pos_iou = float(train_cfg.get("pos_iou", 0.5))
        self.neg_iou = float(train_cfg.get("neg_iou", 0.1))
        self.max_candidates = train_cfg.get("listwise_max_candidates")
        self.listwise_neg_policy = train_cfg.get("listwise_neg_policy")
        self.hard_neg_weight = train_cfg.get("hard_neg_weight")
        self.hard_neg_margin = train_cfg.get("hard_neg_margin")
        self.hard_neg_pos_strategy = train_cfg.get("hard_neg_pos_strategy")

        cache_root = train_cfg.get("offline_cache_root") or os.path.join(
            "work", "verify", "cache", self.dataset_name
        )
        if not os.path.isabs(cache_root):
            cache_root = os.path.join(REPO_ROOT, cache_root)
        self.offline_cache_root = os.path.abspath(cache_root)
        self.cache_split_root = os.path.join(self.offline_cache_root, self.split)
        if not os.path.isdir(self.cache_split_root):
            raise FileNotFoundError(
                f"Verifier cache not found: {self.cache_split_root} (build it with grv_sam3.pools.verify_cache)"
            )

        self._meta = _load_meta_expressions(self.split_root)
        self._samples = self._build_samples(train_cfg.get("max_videos"), train_cfg.get("max_expressions"))
        if not self._samples:
            raise RuntimeError(f"No cached expressions under {self.cache_split_root}")

    def _exp_dir(self, video_id: str, exp_id: int) -> str:
        return os.path.join(self.cache_split_root, str(video_id), str(exp_id))

    def _build_samples(self, max_videos=None, max_expressions=None) -> List[Dict]:
        samples = []
        videos = list(self._meta.get("videos", {}).items())
        if max_videos:
            videos = videos[: int(max_videos)]
        for video_id, video_meta in videos:
            expressions = list(video_meta.get("expressions", {}).items())
            if max_expressions:
                expressions = expressions[: int(max_expressions)]
            for exp_id, exp_data in expressions:
                if not os.path.exists(os.path.join(self._exp_dir(video_id, int(exp_id)), "meta.json")):
                    continue
                samples.append(
                    {"video_id": video_id, "exp_id": int(exp_id), "expression": exp_data.get("exp", "")}
                )
        return samples

    def __len__(self) -> int:
        return len(self._samples)

    def _trim_candidate_ids(self, obj_ids: List[int], iou_map: Dict[int, float]) -> List[int]:
        if (
            not self.max_candidates
            or int(self.max_candidates) <= 0
            or len(obj_ids) <= int(self.max_candidates)
        ):
            return obj_ids
        return sorted(obj_ids, key=lambda oid: iou_map.get(int(oid), 0.0), reverse=True)[
            : int(self.max_candidates)
        ]

    def __getitem__(self, idx: int) -> Dict:
        sample = self._samples[idx]
        video_id, exp_id = sample["video_id"], sample["exp_id"]
        key = f"{video_id}/{exp_id}"
        with open(os.path.join(self._exp_dir(video_id, exp_id), "meta.json"), "r", encoding="utf-8") as f:
            meta = json.load(f)
        if (str(meta.get("video_id", video_id)), str(meta.get("exp_id", exp_id))) != (
            str(video_id),
            str(exp_id),
        ):
            raise RuntimeError(f"invalid cache entry for {key}; rebuild the cache")

        expression = meta.get("expression", sample["expression"])
        draw = draw_bbox if contains_color_attribute(expression) else overlay_mask
        iou_map = {int(k): float(v) for k, v in meta.get("iou_map", {}).items()}
        if not iou_map:
            raise RuntimeError(f"empty candidate pool in cache entry {key}")
        obj_ids = self._trim_candidate_ids([int(o) for o in (meta.get("obj_ids") or list(iou_map))], iou_map)

        video_path = meta.get("video_path") or os.path.join(self.split_root, "JPEGImages", video_id)
        frame_files = _list_frame_files(video_path)
        if not frame_files:
            raise FileNotFoundError(f"no frames for {key}: {video_path}")

        frame_indices_map = meta.get("frame_indices", {})
        frame_pad = int(meta.get("frame_pad", 0))
        frame_cache: Dict[int, np.ndarray] = {}
        candidates = []
        for obj_id in obj_ids:
            frames_with_obj = frame_indices_map.get(str(obj_id)) or frame_indices_map.get(obj_id)
            mask_dir = os.path.join(self._exp_dir(video_id, exp_id), "masks", f"obj_{obj_id}")
            if not frames_with_obj or not os.path.isdir(mask_dir):
                continue
            frame_indices = sample_indices([int(x) for x in frames_with_obj], self.num_frames)
            frames, masks = [], []
            for frame_idx in frame_indices:
                if frame_idx >= len(frame_files):
                    continue
                name = f"{frame_idx:0{frame_pad}d}.png" if frame_pad > 0 else f"{frame_idx}.png"
                mask_path = os.path.join(mask_dir, name)
                if not os.path.exists(mask_path):
                    continue
                frame = frame_cache.get(frame_idx)
                if frame is None:
                    frame = frame_cache[frame_idx] = np.array(
                        Image.open(frame_files[frame_idx]).convert("RGB")
                    )
                mask = (np.array(Image.open(mask_path)) > 0).astype(np.uint8)
                masks.append(mask)
                frames.append(Image.fromarray(draw(frame, mask)))
            if frames:
                candidates.append(
                    {
                        "obj_id": obj_id,
                        "frames": frames,
                        "masks": masks,
                        "obj_iou": float(iou_map.get(obj_id, 0.0)),
                        "frame_indices": frame_indices,
                    }
                )
        if not candidates:
            raise RuntimeError(f"no readable candidate in cache entry {key}")

        return {
            "dataset_name": self.dataset_name,
            "video_id": video_id,
            "exp_id": exp_id,
            "expression": expression,
            "candidates": candidates,
            "pos_obj_ids": [c["obj_id"] for c in candidates if c["obj_iou"] >= self.pos_iou],
            "neg_obj_ids": [c["obj_id"] for c in candidates if c["obj_iou"] <= self.neg_iou],
            "iou_map": iou_map,
            "listwise_neg_policy": self.listwise_neg_policy,
            "hard_neg_weight": self.hard_neg_weight,
            "hard_neg_margin": self.hard_neg_margin,
            "hard_neg_pos_strategy": self.hard_neg_pos_strategy,
        }
