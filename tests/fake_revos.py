"""A tiny fake ReVOS train split for the label tests."""

import json

import numpy as np
from PIL import Image
from pycocotools import mask as mu


def rle(m):
    r = mu.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode()
    return r


def make_data(tmp, n_videos=2):
    root = tmp / "revos"
    H, W, T = 90, 120, 12
    masks, videos = {}, {}
    for vi, vid in enumerate(["A/v0", "B/v1"] + [f"C/v{i}" for i in range(2, n_videos)]):
        (root / vid).mkdir(parents=True)
        frames = [f"{i:05d}" for i in range(T)]
        for f in frames:
            Image.fromarray((np.random.rand(H, W, 3) * 255).astype(np.uint8)).save(root / vid / f"{f}.jpg")
        exps = {}
        for oi in range(2):
            aid = str(1000 * (vi + 1) + oi)
            seq = []
            for t in range(T):
                m = np.zeros((H, W), bool)
                if not (oi == 1 and t < 4):
                    m[10 + 5 * oi : 40 + 5 * oi, 10 + 30 * oi : 50 + 30 * oi] = True
                seq.append(rle(m) if m.any() else None)
            masks[aid] = seq
            exps[str(len(exps))] = {"exp": f"the dog {oi}", "anno_id": [int(aid)], "type_id": 0}
            exps[str(len(exps))] = {"exp": f"what can bark {oi}?", "anno_id": [int(aid)], "type_id": 1}
            exps[str(len(exps))] = {"exp": f"another dog {oi}", "anno_id": [int(aid)], "type_id": 0}
        exps[str(len(exps))] = {
            "exp": "both",
            "anno_id": [1000 * (vi + 1), 1000 * (vi + 1) + 1],
            "type_id": 1,
        }
        exps[str(len(exps))] = {"exp": "nothing", "anno_id": [], "type_id": 2}
        videos[vid] = {"frames": frames, "expressions": exps}
    # an object referred only by a multi-target expression
    masks["9999"] = [rle(np.ones((H, W), bool))] * T
    videos["B/v1"]["expressions"]["99"] = {"exp": "the group", "anno_id": [2000, 9999], "type_id": 0}
    (root / "meta_expressions_train_.json").write_text(json.dumps({"videos": videos}))
    (root / "mask_dict.json").write_text(json.dumps(masks))
    return root
