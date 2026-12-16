"""SAM3-DMS concept recall used to build the candidate pools (recall 24 -> keep 7 by summed score).

SAM3 output depends only on (video, word), so the pool builder runs each unique pair once and shares
the pool across every expression that uses that word.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict

import numpy as np

from grv_sam3.paths import SAM3_DMS_DIR


class DMSRecaller:
    """SAM3-DMS concept recall for one (video, word): top_k instances, then the best `keep` by summed score."""

    def __init__(self, sam3_ckpt: str, mem_fraction: float = 0.0):
        import torch

        from grv_sam3.pipeline.core import DMSConceptRecall

        if mem_fraction > 0:
            torch.cuda.set_per_process_memory_fraction(mem_fraction, 0)
        self.torch = torch
        self.model = DMSConceptRecall(
            str(SAM3_DMS_DIR),
            sam3_ckpt,
            gpus_to_use=[0],
            async_loading_frames=True,
            offload_video_to_cpu=True,
            offload_output_to_cpu_for_eval=True,
        )

    def __call__(self, video_dir: str, word: str, top_k: int, keep: int):
        torch = self.torch
        masks: Dict[int, Dict[int, np.ndarray]] = {}
        scores: Dict[int, float] = defaultdict(float)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t, ms, ss in self.model.recall_all_instances_stream(video_dir, word, candidate_top_k=top_k):
                masks[t] = ms
                for k in ms:
                    scores[k] += float(ss[k])
        return masks, dict(scores)
