"""Checks on stage outputs that later stages read."""

import numpy as np


def validate_heat(path):
    """A Ground response-map npz must hold finite responses, the image grid, frame stems and the merge size."""
    with np.load(path, allow_pickle=False) as z:
        required = {"responses", "image_grid_thw", "frame_stems", "merge"}
        if not required <= set(z.files) or not np.isfinite(z["responses"]).all():
            raise ValueError(f"invalid response map: {path}")
