"""Repository locations shared by the training and inference code.

GRV_WORK (default <repo>/work) holds everything produced by training: Ground data and checkpoints,
Ground outputs on the train videos, candidate pools, the Verify cache and checkpoints.
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = Path(os.environ.get("GRV_WORK", REPO_ROOT / "work"))
CONFIG_DIR = REPO_ROOT / "configs"
SAM3_DMS_DIR = REPO_ROOT / "third_party" / "SAM3-DMS"
PRETRAINED_DIR = Path(os.environ.get("GRV_PRETRAINED", REPO_ROOT / "pretrained"))
LABEL_DIR = Path(os.environ.get("GRV_LABELS", REPO_ROOT / "data" / "labels"))
