"""Read a text pool into candidate tubes {obj_id: {frame position: bool mask}} and their SAM3 score sums."""

import gzip
import json
from pathlib import Path
from grv_sam3.data.gt import decode


def load_text_pool(path):
    with gzip.open(Path(path), "rt") as f:
        d = json.load(f)
    if d.get("error") or not d.get("provenance"):
        raise ValueError(f"not a validated text pool (grv_sam3.pools.text_pools): {path}")
    tubes = {}
    for oid, seq in d["rles"].items():
        tube = {}
        for t, r in enumerate(seq):
            m = decode(r)
            if m is not None and m.any():
                tube[t] = m.astype(bool)
        if tube:
            tubes[int(oid)] = tube
    return tubes, {int(k): float(v) for k, v in d["score_sums"].items()}
