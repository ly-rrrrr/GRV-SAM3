"""Small helpers shared by the inference runner: config loading, frame size, mask composition and RLE."""

import os
from typing import Dict, List, Tuple

import numpy as np
import yaml
from PIL import Image

from grv_sam3.paths import CONFIG_DIR

PROMPT_TEMPLATES = {
    "yesno": CONFIG_DIR / "prompts" / "verify_yesno.txt",
    "yesno_images": CONFIG_DIR / "prompts" / "verify_yesno_images.txt",
}


def load_config(config_path: str) -> Dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def resolve_prompt_template(prompt_type: str) -> str:
    if prompt_type not in PROMPT_TEMPLATES:
        raise ValueError(
            f"unknown Verify prompt type {prompt_type!r}; expected one of {sorted(PROMPT_TEMPLATES)}"
        )
    return str(PROMPT_TEMPLATES[prompt_type])


def infer_video_hw(video_path: str, frame_names: List[str]) -> Tuple[int, int]:
    """(H, W) of the first readable frame."""
    for frame_name in frame_names:
        for ext in (".jpg", ".jpeg", ".png"):
            frame_path = os.path.join(video_path, f"{frame_name}{ext}")
            if os.path.exists(frame_path):
                arr = np.array(Image.open(frame_path))
                return int(arr.shape[0]), int(arr.shape[1])
    raise RuntimeError(f"Unable to infer frame size from {video_path}")


def make_instance_mask(frame_masks: Dict[int, np.ndarray], h: int, w: int) -> np.ndarray:
    """Multi-instance masks -> one uint8 image (object k drawn with gray value (k + 1) * 50 mod 256)."""
    instance_mask = np.zeros((h, w), dtype=np.uint8)
    for obj_id, mask in (frame_masks or {}).items():
        gray_value = ((int(obj_id) + 1) * 50) % 256
        instance_mask = np.bitwise_or(instance_mask, (np.asarray(mask) > 0).astype(np.uint8) * gray_value)
    return instance_mask


def compose_binary_mask(frame_masks: Dict[int, np.ndarray], h: int, w: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    for obj_mask in (frame_masks or {}).values():
        mask = np.maximum(mask, (np.asarray(obj_mask) > 0).astype(np.uint8))
    return mask


def encode_mask_to_rle(mask: np.ndarray) -> Dict:
    from pycocotools import mask as cocomask

    rle = cocomask.encode(np.asfortranarray(mask.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle
