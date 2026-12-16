#!/usr/bin/env python3
"""GRV-SAM3 inference: one pass per expression, the same code for every dataset.

  1. Ground (grv_sam3.ground.predict, run beforehand) gives the concept word and the response map
     on 3 uniform frames. The word reaches the pipeline through --categories.
  2. GRVSAM3Pipeline.predict: counting prompt (N) -> SAM3-DMS concept recall -> candidate tubes
     -> verifier scores -> top N.                                                  => row "words"
  3. Point seeds: response-map blobs not covered by the recalled candidates (coverage < 0.5), the
     top --budget blobs by mass, their peaks -> SAM3 positive click -> full-video tube (skipped if the
     point already lies on a candidate, dropped if tube IoU > --dup-iou, at most --max-new tubes).
  4. The new tubes are scored by the same verifier; top N of (candidates + new tubes) => row "final"
Masks are written keyed by SAM3 frame position (sorted JPEG order), never by int(frame_name).

  python -m grv_sam3.pipeline.runner run --dataset refytvos --config configs/inference.yaml \
      --data-root <Ref-YouTube-VOS> --categories <ground categories json> --heat-dir <ground npz dir> --out <dir>
  python -m grv_sam3.pipeline.runner export  --dataset revos --data-root <revos> --out <dir>   # -> results.json
  python -m grv_sam3.pipeline.runner summary --dataset refytvos --out <dir> --ref "name=eval json"
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from grv_sam3.paths import REPO_ROOT

ROWS = ("words", "final")
POINT_BASE = 1000


# ----------------------------------------------------------------------------- datasets
class Dataset:
    name = ""
    eval_json = ""

    def __init__(self, data_root: str, split: str = "valid", meta_file: str = "") -> None:
        self.root = Path(data_root)
        self.split = split
        self.meta_file = meta_file or self.default_meta

    @property
    def meta_path(self) -> Path:
        raise NotImplementedError

    def video_dir(self, vid: str) -> str:
        raise NotImplementedError

    def videos(self) -> Dict:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))["videos"]

    def gt_loader(self):
        raise NotImplementedError

    def write(
        self,
        out: Path,
        row: str,
        vid: str,
        eid: str,
        meta_frames: List[str],
        pos_of: Dict[str, int],
        masks: Dict[int, Dict[int, np.ndarray]],
        h: int,
        w: int,
        expr: str,
    ) -> None:
        raise NotImplementedError

    def is_written(self, out: Path, row: str, vid: str, eid: str, meta_frames: List[str]) -> bool:
        raise NotImplementedError


class RefYTVOS(Dataset):
    """<root>/<split>/JPEGImages/<vid>/<frame>.jpg ; output <out>/<row>/Annotations/<vid>/<eid>/<frame>.png"""

    name = "refytvos"
    default_meta = "meta_expressions_challenge.json"
    eval_json = "evaluation_results_refytvos.json"

    @property
    def meta_path(self) -> Path:
        return self.root / self.split / self.meta_file

    def video_dir(self, vid: str) -> str:
        return str(self.root / self.split / "JPEGImages" / vid)

    def gt_loader(self):
        from grv_sam3.recall.utils import PngDirGT

        return PngDirGT(
            str(self.root / self.split / "Annotations" / "{video_id}" / "{exp_id}" / "{frame}.png")
        )

    def write(self, out, row, vid, eid, meta_frames, pos_of, masks, h, w, expr):
        from PIL import Image
        from grv_sam3.pipeline.mask_io import make_instance_mask

        d = out / row / "Annotations" / vid / str(eid)
        d.mkdir(parents=True, exist_ok=True)
        for name in meta_frames:
            fm = masks.get(pos_of[name], {}) if name in pos_of else {}
            Image.fromarray(make_instance_mask(fm, h, w)).save(d / f"{name}.png")

    def is_written(self, out, row, vid, eid, meta_frames):
        d = out / row / "Annotations" / vid / str(eid)
        return all((d / f"{n}.png").is_file() for n in meta_frames)


class ReVOS(Dataset):
    """<root>/<vid>/<frame>.jpg ; output <out>/<row>/pred/<vid>/<eid>.json, merged by `export` into results.json"""

    name = "revos"
    default_meta = "meta_expressions_valid_.json"
    eval_json = "revos_valid_official.json"

    @property
    def meta_path(self) -> Path:
        return self.root / self.meta_file

    def video_dir(self, vid: str) -> str:
        return str(self.root / vid)

    def gt_loader(self):
        from grv_sam3.recall.utils import ReVOSGT

        return ReVOSGT(str(self.root / "mask_dict.json"), str(self.meta_path))

    @staticmethod
    def pred_path(out: Path, row: str, vid: str, eid: str) -> Path:
        return out / row / "pred" / vid / f"{eid}.json"

    def write(self, out, row, vid, eid, meta_frames, pos_of, masks, h, w, expr):
        from grv_sam3.pipeline.mask_io import compose_binary_mask, encode_mask_to_rle

        rles = [
            encode_mask_to_rle(compose_binary_mask(masks.get(pos_of[n], {}) if n in pos_of else {}, h, w))
            for n in meta_frames
        ]
        p = self.pred_path(out, row, vid, eid)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {"video_id": vid, "exp_id": eid, "exp": expr, "frames": meta_frames, "prediction_masks": rles}
            ),
            encoding="utf-8",
        )

    def is_written(self, out, row, vid, eid, meta_frames):
        return self.pred_path(out, row, vid, eid).is_file()


class DAVIS17(RefYTVOS):
    """<root>/<split>/JPEGImages/<vid>/<frame>.jpg, meta <root>/meta_expressions/<split>/meta_expressions.json;
    output PNGs like Ref-YTVOS, scored by grv_sam3.eval.davis17."""

    name = "davis17"
    default_meta = "meta_expressions.json"
    eval_json = "evaluation_results_davis17.json"

    @property
    def meta_path(self) -> Path:
        return self.root / "meta_expressions" / self.split / self.meta_file

    def gt_loader(self):
        from grv_sam3.recall.utils import PaletteGT

        return PaletteGT(str(self.root / self.split / "Annotations"), str(self.meta_path))


class MeViS(ReVOS):
    """<root>/<split>/JPEGImages/<vid>/<frame>.jpg (split valid_u); output RLE json like ReVOS, merged by
    `export` into results.json for grv_sam3.eval.mevis."""

    name = "mevis"
    default_meta = "meta_expressions.json"
    eval_json = "mevis_valu.json"

    @property
    def meta_path(self) -> Path:
        return self.root / self.split / self.meta_file

    def video_dir(self, vid: str) -> str:
        return str(self.root / self.split / "JPEGImages" / vid)

    def gt_loader(self):
        from grv_sam3.recall.utils import ReVOSGT

        return ReVOSGT(str(self.root / self.split / "mask_dict.json"), str(self.meta_path))


class ReasonVOS(Dataset):
    """<root>/JPEGImages/<vid>/<frame>.jpg ; meta = meta.json written by `grv_sam3.pipeline.reasonvos prepare`;
    output <out>/<row>/<vid_key>/<exp_id>/<frame>.png (0/255), the official --pred_path layout."""

    name = "reasonvos"
    default_meta = "meta.json"
    eval_json = "eval_reasonvos.json"

    def __init__(self, data_root: str, split: str = "", meta_file: str = "") -> None:
        super().__init__(data_root, split, meta_file)
        self._videos = None

    @property
    def meta_path(self) -> Path:
        p = Path(self.meta_file)
        return p if p.is_absolute() else self.root / p

    def videos(self) -> Dict:
        if self._videos is None:
            self._videos = json.loads(self.meta_path.read_text(encoding="utf-8"))["videos"]
        return self._videos

    def video_dir(self, vid: str) -> str:
        return str(self.root / "JPEGImages" / vid)

    def gt_loader(self):
        from grv_sam3.data import reasonvos as rv

        return rv.GT(self.root, {"videos": self.videos()})

    def write(self, out, row, vid, eid, meta_frames, pos_of, masks, h, w, expr):
        from PIL import Image
        from grv_sam3.data import reasonvos as rv

        d = rv.pred_dir(out, row, self.videos()[vid]["expressions"][str(eid)])
        d.mkdir(parents=True, exist_ok=True)
        for name in meta_frames:
            fm = masks.get(pos_of[name], {}) if name in pos_of else {}
            Image.fromarray(rv.union_mask(fm, h, w)).save(d / f"{name}.png")

    def is_written(self, out, row, vid, eid, meta_frames):
        from grv_sam3.data import reasonvos as rv

        d = rv.pred_dir(out, row, self.videos()[vid]["expressions"][str(eid)])
        return all((d / f"{n}.png").is_file() for n in meta_frames)


DATASETS = {"refytvos": RefYTVOS, "revos": ReVOS, "davis17": DAVIS17, "mevis": MeViS, "reasonvos": ReasonVOS}
RLE_SETS = ("revos", "mevis")  # per-expression RLE json -> results.json; the others write PNGs
DEFAULT_SPLIT = {
    "refytvos": "valid",
    "revos": "valid",
    "davis17": "valid",
    "mevis": "valid_u",
    "reasonvos": "",
}


# ----------------------------------------------------------------------------- helpers
def _bool(m) -> np.ndarray:
    a = np.asarray(m)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    return a > 0


def candidates_of(all_masks: Dict[int, Dict[int, np.ndarray]]) -> Dict[int, Dict[int, np.ndarray]]:
    out: Dict[int, Dict[int, np.ndarray]] = {}
    for t, fm in all_masks.items():
        for o, m in fm.items():
            out.setdefault(int(o), {})[int(t)] = _bool(m)
    return out


def select(scores: Dict[int, Optional[float]], k: int) -> List[int]:
    """SemanticDiscriminator.score_and_filter's rule: ids ascending, stable sort by score desc, top k."""
    valid = [i for i in sorted(scores) if scores[i] is not None]
    return sorted(valid, key=lambda i: scores[i], reverse=True)[: max(int(k), 0)]


def on_any(pt, masks) -> bool:
    for m in masks:
        h, w = m.shape
        x, y = min(int(pt[0] * w), w - 1), min(int(pt[1] * h), h - 1)
        if m[y, x]:
            return True
    return False


def load_heat(path: Path, pos_of: Dict[str, int]):
    """npz from grv_sam3.ground.predict; its frames are mapped to SAM3 positions through frame_stems."""
    z = np.load(path)
    R = z["responses"].astype(np.float32)
    fidx = [pos_of[str(s)] for s in z["frame_stems"]]
    return R, z["image_grid_thw"], int(z["merge"]), fidx


def masks_of(tubes: Dict[int, Dict[int, np.ndarray]], ids: List[int]) -> Dict[int, Dict[int, np.ndarray]]:
    out: Dict[int, Dict[int, np.ndarray]] = {}
    for o in ids:
        for t, m in tubes.get(o, {}).items():
            out.setdefault(int(t), {})[o] = m
    return out


def point_seeds(
    a,
    pipe,
    video_path: str,
    cands: Dict[int, Dict[int, np.ndarray]],
    heat: Path,
    pos_of: Dict[str, int],
    category: str,
    offload: bool,
):
    """Point seeds, "separate" mode: each click is tracked in its own SAM3 session (used to build the
    verifier training pools; selectable at inference with --point-mode separate).
    Returns (new tubes [{pos: bool mask}], info for the log record)."""
    from grv_sam3.recall.utils import tube_iou
    from grv_sam3.recall.sam3_session import SAM3Session
    from grv_sam3.recall.point_seeds import select_seeds

    new: List[Dict[int, np.ndarray]] = []
    info: Dict = {}
    if not heat.is_file():
        raise FileNotFoundError(f"Ground response map missing: {heat}")
    R, grid, merge, fidx = load_heat(heat, pos_of)
    sel = select_seeds(
        R,
        grid,
        fidx,
        cands,
        merge=merge,
        agg=a.agg,
        abs_thr=a.abs_thr,
        rel_thr=a.rel_thr,
        coverage_thr=a.coverage_thr,
        budget=a.budget,
    )
    blobs = sorted(sel["uncovered"], key=lambda b: -b.mass)[: a.budget]
    info.update(
        n_blobs=len(sel["blobs"]), n_uncovered=len(sel["uncovered"]), seeds=[b.to_json() for b in blobs]
    )
    if blobs:
        pts = []
        with SAM3Session(pipe.sam3_recall.predictor, video_path, offload) as sess:
            sess.warm_text = category or None
            base = list(cands.values())
            for b in blobs:
                t = b.frame_idx
                for pt in b.peaks:
                    if len(new) >= a.max_new:
                        break
                    if on_any(pt, [tb[t] for tb in base + new if t in tb]):
                        continue
                    tube = sess.track_seed(t, points=[pt], labels=[1])
                    if tube and not any(tube_iou(tube, o) > a.dup_iou for o in base + new):
                        new.append({int(f): _bool(m) for f, m in tube.items()})
                        pts.append({"frame": t, "point": [float(x) for x in pt]})
        info["point_info"] = pts
    return new, info


def propagate_points_jointly(sess, seeds, n_frames: int) -> Dict[int, Dict[int, np.ndarray]]:
    """All point seeds of one expression as separate objects in ONE fresh SAM3 session, one propagation
    in both directions from the middle frame. Returns {POINT_BASE + i: {frame position: bool mask}}."""
    import torch
    from grv_sam3.recall.sam3_session import _np

    if not seeds:
        return {}
    sess.reset()
    ids = [POINT_BASE + i for i in range(len(seeds))]
    for oid, (frame, point) in zip(ids, seeds):
        sess.p.handle_request(
            dict(
                type="add_prompt",
                session_id=sess.sid,
                frame_index=int(frame),
                points=torch.tensor([point], dtype=torch.float32),
                point_labels=torch.tensor([1], dtype=torch.int32),
                obj_id=oid,
            )
        )
    tubes = {oid: {} for oid in ids}
    seen, shape = set(), None
    req = dict(
        type="propagate_in_video",
        session_id=sess.sid,
        propagation_direction="both",
        start_frame_index=n_frames // 2,
    )
    for resp in sess.p.handle_stream_request(req):
        t = int(resp["frame_index"])
        seen.add(t)
        output = resp.get("outputs") or {}
        masks = output.get("out_binary_masks")
        if masks is None:
            continue
        masks = _np(masks)
        if masks.ndim >= 3:
            shape = masks.shape[-2:]
        for k, oid in enumerate(_np(output.get("out_obj_ids", [])).reshape(-1).tolist()):
            if int(oid) not in tubes:
                raise RuntimeError(f"unexpected object {oid} in the point session")
            tubes[int(oid)][t] = masks[k].reshape(shape).astype(bool)
    if seen != set(range(n_frames)) or shape is None:
        raise RuntimeError("point propagation did not return every frame")
    for tube in tubes.values():  # frames where SAM3 dropped the object are empty
        for t in range(n_frames):
            tube.setdefault(t, np.zeros(shape, dtype=bool))
    return tubes


def point_seeds_joint(
    a,
    pipe,
    video_path: str,
    cands: Dict[int, Dict[int, np.ndarray]],
    heat: Path,
    pos_of: Dict[str, int],
    category: str,
    offload: bool,
):
    """Point seeds, default inference mode: up to 2 uncovered blobs, up to 3 peaks each, all clicks
    propagated together (propagate_points_jointly); at most 3 new tubes."""
    from grv_sam3.recall.utils import tube_iou
    from grv_sam3.recall.sam3_session import SAM3Session
    from grv_sam3.recall.point_seeds import select_seeds

    if not heat.is_file():
        raise FileNotFoundError(f"Ground response map missing: {heat}")
    budget, max_new = min(a.budget, 2), min(a.max_new, 3)
    R, grid, merge, fidx = load_heat(heat, pos_of)
    sel = select_seeds(
        R,
        grid,
        fidx,
        cands,
        merge=merge,
        agg=a.agg,
        abs_thr=a.abs_thr,
        rel_thr=a.rel_thr,
        coverage_thr=a.coverage_thr,
        budget=budget,
    )
    blobs = sorted(sel["uncovered"], key=lambda b: -b.mass)[:budget]
    seeds = []
    for b in blobs:
        t = b.frame_idx
        for pt in b.peaks[:3]:
            if on_any(pt, [tb[t] for tb in cands.values() if t in tb]):
                continue
            seed = (int(t), tuple(float(x) for x in pt))
            if seed not in seeds:
                seeds.append(seed)
    info = dict(
        n_blobs=len(sel["blobs"]),
        n_uncovered=len(sel["uncovered"]),
        seeds=[b.to_json() for b in blobs],
        point_mode="joint",
        point_prompts=[dict(frame=t, point=p, obj_id=POINT_BASE + i) for i, (t, p) in enumerate(seeds)],
        point_info=[],
    )
    new: List[Dict[int, np.ndarray]] = []
    if seeds:
        with SAM3Session(pipe.sam3_recall.predictor, video_path, offload) as sess:
            tubes = propagate_points_jointly(sess, seeds, len(pos_of))
        for i, (t, pt) in enumerate(seeds):
            tube = tubes[POINT_BASE + i]
            if not any(_bool(m).any() for m in tube.values()):
                continue
            if any(tube_iou(tube, o) > a.dup_iou for o in list(cands.values()) + new):
                continue
            new.append({int(f): _bool(m) for f, m in tube.items()})
            info["point_info"].append(dict(frame=t, point=pt, source_obj_id=POINT_BASE + i))
            if len(new) >= max_new:
                break
    return new, info


POINT_MODES = {"joint": point_seeds_joint, "separate": point_seeds}


def word_coverage(categories: str, ds: Dataset, videos: Dict) -> tuple:
    """(#expressions with a Ground word, total, first missing) under the pipeline's lookup key."""
    recs = json.loads(Path(categories).read_text(encoding="utf-8"))
    recs = recs.get("records", recs) if isinstance(recs, dict) else recs
    have = {
        (str(r.get("video_id", "")).strip(), str(r.get("expression", "")).strip())
        for r in recs
        if str(r.get("pred_category") or r.get("category") or "").strip()
    }
    n = ok = 0
    first = None
    for vid, v in videos.items():
        for eid, e in v["expressions"].items():
            n += 1
            if (vid, str(e.get("exp", "")).strip()) in have:
                ok += 1
            elif first is None:
                first = f"{vid}/{eid}"
    return ok, n, first


def install_recall_cache(recall, max_bytes: float) -> None:
    """Memoise SAM3 text recall per (video, word, budgets) for the current video only.

    Expressions of one video often share the word, and predict() re-runs the same deterministic SAM3
    propagation for each. Results above max_bytes are not kept (huge videos just run as before)."""
    orig = recall.recall_all_instances_stream
    state = {"video": None, "items": {}}

    def cached(video_path, category, **kw):
        key = (category, tuple(sorted((k, v) for k, v in kw.items() if k != "session_id")))
        if state["video"] != video_path:
            state.update(video=video_path, items={})
        if key in state["items"]:
            for f, m, s in state["items"][key]:
                yield f, dict(m), dict(s)
            return
        keep, size = [], 0
        for f, m, s in orig(video_path, category, **kw):
            if keep is not None:
                size += sum(int(np.asarray(x).nbytes) for x in m.values())
                if size <= max_bytes:
                    keep.append((f, dict(m), dict(s)))
                else:
                    keep = None
            yield f, m, s
        if keep is not None:
            state["items"][key] = keep

    recall.recall_all_instances_stream = cached


def _repo_path(p):
    """Config paths are relative to the repository root."""
    if not p:
        return p
    return str(p) if os.path.isabs(str(p)) else str(REPO_ROOT / p)


def build_pipeline(a):
    import grv_sam3.pipeline.core as core
    from grv_sam3.pipeline.mask_io import load_config, resolve_prompt_template

    cfg = load_config(a.config)
    m, vt, dc = cfg["model"], cfg.get("visual_tube", {}), cfg.get("discrimination", {})
    ce = dict(cfg.get("concept_extraction", {}))
    ce["category_override_cache_path"] = a.categories  # Ground words
    if ce.get("category_prompt_path"):
        ce["category_prompt_path"] = _repo_path(ce["category_prompt_path"])
    if vt.get("sampling_strategy", "uniform") != "uniform":
        raise SystemExit("the runner uses uniform tube sampling")
    prompt_type = dc.get("prompt_type", "yesno_images")
    pipe = core.GRVSAM3Pipeline(
        mllm_path=_repo_path(m.get("mllm_path")),
        base_mllm_path=_repo_path(a.base_mllm or m.get("base_mllm_path")),
        mllm_adapter_path=_repo_path(a.adapter or m.get("mllm_adapter_path")),
        visual_tube_temp_dir=str(Path(a.out) / "visual_tubes_temp"),
        sam3_checkpoint=_repo_path(a.sam3_checkpoint or m["sam3_checkpoint"]),
        num_tube_frames=int(a.num_tube_frames or cfg.get("pipeline", {}).get("num_tube_frames", 4)),
        model_type=m.get("model_type", "qwen3"),
        prompt_type=prompt_type,
        prompt_template_path=resolve_prompt_template(prompt_type),
        visualization_style=vt.get("visualization_style", "mask"),
        concept_config=ce,
        sam3_recall_cfg=cfg.get("sam3_recall", {}) or {},
    )
    if dc.get("prompt_type") == "yesno_images":
        from grv_sam3.verify.model import Qwen3VLCandidateMatcher

        expected = Qwen3VLCandidateMatcher._build_prompt(None, "{referring_expression}")
        if pipe.discriminator.prompt_template.strip() != expected:
            raise ValueError("Inference prompt differs from training")
        pipe.discriminator.prompt_template = expected
        pipe.discriminator.bbox_prompt_template = expected
        print("[alignment] exact training prompt, independent images, same text for mask/bbox", flush=True)
    if a.recall_cache_gb > 0:
        install_recall_cache(pipe.sam3_recall, a.recall_cache_gb * 1e9)
    offload = bool((cfg.get("sam3_recall") or {}).get("offload_video_to_cpu", False))
    return pipe, core, offload


# ----------------------------------------------------------------------------- run (GPU)
def run(a) -> None:
    ds = DATASETS[a.dataset](a.data_root, a.split, a.meta_file)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = ds.videos()
    ok, n, first = word_coverage(a.categories, ds, videos)
    print(f"[run] Ground words: {ok}/{n} expressions", flush=True)
    if ok < n and not a.allow_missing_words:
        raise SystemExit(
            f"{n - ok} expressions have no Ground word in {a.categories} (first {first}); "
            "finish the heat step first, or pass --allow-missing-words (they fall back to the extractor's word)"
        )
    vids = sorted(videos)[: a.limit] if a.limit else sorted(videos)
    res_path = out / "scores.jsonl"
    mode_file = out / "point_mode.json"
    if mode_file.is_file() and json.loads(mode_file.read_text())["point_mode"] != a.point_mode:
        raise SystemExit(f"{out} holds results of another point mode; use a new --out")
    if res_path.is_file() and not mode_file.is_file():
        raise SystemExit(f"{out} holds results of an unknown point mode; use a new --out")
    mode_file.write_text(json.dumps({"point_mode": a.point_mode}))
    done = set()
    if res_path.is_file():
        done = {json.loads(l)["key"] for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    todo = [(v, e) for v in vids for e in videos[v]["expressions"] if f"{v}/{e}" not in done]
    print(
        f"[run] {a.dataset}: {sum(len(videos[v]['expressions']) for v in vids)} expressions, {len(todo)} to run",
        flush=True,
    )
    if not todo:
        return

    pipe, core, offload = build_pipeline(a)
    from grv_sam3.pipeline.mask_io import infer_video_hw
    from grv_sam3.recall.utils import list_frames, video_j
    import torch

    gt_loader = ds.gt_loader() if a.gt else None
    t_start, n_err = time.time(), 0
    for n_done, (vid, eid) in enumerate(todo, 1):
        key = f"{vid}/{eid}"
        t0 = time.time()
        try:
            video_path = ds.video_dir(vid)
            meta_frames = [str(x) for x in videos[vid]["frames"]]
            sam3_frames = list_frames(video_path)  # SAM3's frame order = mask dict keys
            pos_of = {s: i for i, s in enumerate(sam3_frames)}
            h, w = (int(x) for x in infer_video_hw(video_path, meta_frames))
            expr = videos[vid]["expressions"][eid].get("exp", "")

            final_masks, _, det = pipe.predict(video_path, expr, return_details=True)
            all_masks = det.get("all_masks") or {}
            k = max(int(det.get("num_targets") or 1), 1)
            category = det.get("category") or det.get("primary_category") or ""
            scores = {
                int(o): (None if d.get("score") is None else float(d["score"]))
                for o, d in (det.get("scores") or {}).items()
            }
            words_sel = [int(x) for x in det.get("selected_candidates", [])]
            cands = candidates_of(all_masks)
            rec = {
                "key": key,
                "video_id": vid,
                "exp_id": str(eid),
                "expression": expr,
                "category": category,
                "num_targets": k,
                "cand_ids": sorted(cands),
                "words_selected": words_sel,
            }

            heat = Path(a.heat_dir) / vid / f"{eid}.npz"
            new, info = POINT_MODES[a.point_mode](a, pipe, video_path, cands, heat, pos_of, category, offload)
            rec.update(info)
            pids = [POINT_BASE + i for i in range(len(new))]
            if new:
                pm = masks_of(dict(zip(pids, new)), pids)
                style = "bbox" if core.contains_color_attribute(expr) else pipe._original_visualization_style
                pipe.tube_builder.visualization_style = style
                try:
                    tubes = pipe.tube_builder.build_tubes(video_path, pm, expr)
                    _, d2 = pipe.discriminator.score_and_filter(
                        tubes, expr, k, return_details=True, visualization_style=style
                    )
                finally:
                    pipe.tube_builder.visualization_style = pipe._original_visualization_style
                for o, d in d2.items():
                    scores[int(o)] = None if d.get("score") is None else float(d["score"])
            final_sel = select(scores, k) if new else words_sel
            rec.update(
                point_ids=pids, scores={str(o): s for o, s in scores.items()}, final_selected=final_sel
            )

            tubes_all = dict(cands)
            tubes_all.update(zip(pids, new))
            ds.write(out, "words", vid, eid, meta_frames, pos_of, final_masks, h, w, expr)
            ds.write(out, "final", vid, eid, meta_frames, pos_of, masks_of(tubes_all, final_sel), h, w, expr)

            if gt_loader is not None:
                gt = gt_loader(vid, eid, sam3_frames)
                jb = [video_j(t, gt) for t in cands.values()]
                jp = [video_j(t, gt) for t in new]
                rec.update(
                    pool_j_words=max(jb, default=0.0),
                    pool_j_final=max(jb + jp, default=0.0),
                    j_point_tubes=jp,
                )
            rec["sec"] = round(time.time() - t0, 1)
            with open(
                res_path, "a", encoding="utf-8"
            ) as f:  # written last: a sample counts as done only here
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            el = time.time() - t_start
            print(
                f"[{n_done}/{len(todo)}] {key} '{category}' k={k} cands={len(cands)} +pt={len(new)} "
                f"sel {words_sel}->{final_sel} {rec['sec']}s (eta {el / n_done * (len(todo) - n_done) / 3600:.1f} h)",
                flush=True,
            )
        except torch.OutOfMemoryError:
            raise
        except Exception as e:  # not written to scores.jsonl, so a re-run retries it
            if "out of memory" in str(e).lower():
                raise
            n_err += 1
            import traceback

            print(f"[error] {key}: {type(e).__name__}: {e}\n{traceback.format_exc()}", flush=True)
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if n_err:
        print(f"[run] {n_err} expressions failed; re-run the same command to retry them", flush=True)
        raise SystemExit(3)


# ----------------------------------------------------------------------------- export (ReVOS) / summary
def export(a) -> int:
    """ReVOS: merge per-expression predictions into <out>/<row>/results.json (missing -> empty mask)."""
    ds = DATASETS[a.dataset](a.data_root, a.split, a.meta_file)
    out = Path(a.out)
    videos = ds.videos()
    rc = 0
    if a.dataset not in RLE_SETS:
        for row in ROWS:
            miss = [
                f"{v}/{e}"
                for v, d in videos.items()
                for e in d["expressions"]
                if not ds.is_written(out, row, v, e, [str(x) for x in d["frames"]])
            ]
            (out / row).mkdir(parents=True, exist_ok=True)
            (out / row / "missing.txt").write_text("\n".join(miss), encoding="utf-8")
            print(f"[export] {row}: missing {len(miss)}")
            rc = rc or (2 if miss else 0)
        return rc
    from grv_sam3.recall.utils import encode_rle

    for row in ROWS:
        res, miss = {}, []
        for vid, v in videos.items():
            frames = [str(x) for x in v["frames"]]
            for eid, info in v["expressions"].items():
                p = ReVOS.pred_path(out, row, vid, eid)
                if p.is_file():
                    res.setdefault(vid, {})[eid] = json.loads(p.read_text(encoding="utf-8"))
                else:
                    miss.append(f"{vid}/{eid}")
                    if "height" in v and "width" in v:
                        hw = (int(v["height"]), int(v["width"]))
                    else:
                        from PIL import Image
                        from grv_sam3.recall.utils import frame_path

                        with Image.open(frame_path(ds.video_dir(vid), frames[0])) as im:
                            hw = (im.size[1], im.size[0])
                    empty = encode_rle(np.zeros(hw, bool))
                    res.setdefault(vid, {})[eid] = {
                        "video_id": vid,
                        "exp_id": eid,
                        "exp": info.get("exp", ""),
                        "frames": frames,
                        "prediction_masks": [empty] * len(frames),
                    }
        d = out / row
        d.mkdir(parents=True, exist_ok=True)
        (d / "results.json").write_text(json.dumps(res), encoding="utf-8")
        (d / "missing.txt").write_text("\n".join(miss), encoding="utf-8")
        print(
            f"[export] {row}: {sum(len(x) for x in res.values())} expressions -> {d / 'results.json'}; missing {len(miss)}"
        )
        rc = rc or (2 if miss else 0)
    return rc


NAMES = {"words": "Ground concept (no point seeds)", "final": "GRV-SAM3 (concept + point seeds)"}


def _row(dataset: str, name: str, d: Dict) -> str:
    if dataset == "revos":
        return (
            f"| {name} | {d['referring']['JF']:.2f} | {d['reason']['JF']:.2f} | {d['overall']['J']:.2f} | "
            f"{d['overall']['F']:.2f} | **{d['overall']['JF']:.2f}** |"
        )
    if dataset == "mevis":
        return f"| {name} | {d['J']:.2f} | {d['F']:.2f} | **{d['J&F']:.2f}** |"
    e, v = d["overall_expression_level"], d["overall_video_level"]
    return f"| {name} | {e['J']:.2f} | {e['F']:.2f} | **{e['J&F']:.2f}** | {v['J&F']:.2f} |"


def summary(a) -> None:
    out = Path(a.out)
    ds_cls = DATASETS[a.dataset]
    if a.dataset == "revos":
        head = [
            "# ReVOS valid",
            "",
            "| Run | Referring J&F | Reasoning J&F | Overall J | Overall F | Overall J&F |",
            "|---|---|---|---|---|---|",
        ]
    elif a.dataset == "mevis":
        head = ["# MeViS valid_u", "", "| Run | J | F | J&F |", "|---|---|---|---|"]
    else:
        title = "Ref-DAVIS17 valid" if a.dataset == "davis17" else "Ref-YouTube-VOS valid"
        head = [
            f"# {title}",
            "",
            "| Run | J | F | J&F (per expression) | J&F (per video) |",
            "|---|---|---|---|---|",
        ]
    L = list(head)
    rows = [tuple(x.split("=", 1)) for x in a.ref] + [
        (NAMES[r], str(out / r / ds_cls.eval_json)) for r in ROWS
    ]
    for name, p in rows:
        try:
            L.append(_row(a.dataset, name, json.loads(Path(p).read_text(encoding="utf-8"))))
        except (FileNotFoundError, KeyError) as e:
            L.append(f"| {name} | missing or unreadable: {p} ({type(e).__name__}) |")
    sp = out / "scores.jsonl"
    if sp.is_file():
        rs = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = len(rs)
        trig = sum(1 for r in rs if r.get("point_ids"))
        ch = sum(1 for r in rs if sorted(r["final_selected"]) != sorted(r["words_selected"]))
        picked = sum(1 for r in rs if any(i >= POINT_BASE for i in r["final_selected"]))
        L += [
            "",
            f"- {n} expressions; point tubes added for {trig} (+{sum(len(r.get('point_ids', [])) for r in rs) / max(n, 1):.2f} candidates on average); "
            f"selection changed for {ch}, point tube selected for {picked}.",
            f"- empty concept recall: {sum(1 for r in rs if not r['cand_ids'])}; missing response map: {sum(1 for r in rs if r.get('no_heatmap'))} (should be 0).",
        ]
        if rs and "pool_j_words" in rs[0]:
            b = np.array([r["pool_j_words"] for r in rs])
            p = np.array([r["pool_j_final"] for r in rs])
            L.append(
                f"- pool Recall@0.5: {100 * (b >= 0.5).mean():.2f}% → {100 * (p >= 0.5).mean():.2f}%; "
                f"mean best-candidate J: {100 * b.mean():.2f} → {100 * p.mean():.2f}."
            )
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def add_pool_args(ap) -> None:
    """Arguments that decide the candidate pool. Shared with grv_sam3.verify.cache: same defaults at train and test."""
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "inference.yaml"))
    ap.add_argument(
        "--categories", default="", help="Ground category json (grv_sam3.ground.predict --output-json)"
    )
    ap.add_argument(
        "--heat-dir", default="", help="Ground response-map npz dir (grv_sam3.ground.predict --heat-dir)"
    )
    ap.add_argument("--base-mllm", default="")
    ap.add_argument("--sam3-checkpoint", default="")
    ap.add_argument("--recall-cache-gb", type=float, default=4.0, help="0 = off")
    ap.add_argument("--agg", default="max")
    ap.add_argument("--abs-thr", type=float, default=0.5)
    ap.add_argument("--rel-thr", type=float, default=0.6)
    ap.add_argument("--coverage-thr", type=float, default=0.5)
    ap.add_argument("--budget", type=int, default=2)
    ap.add_argument("--max-new", type=int, default=3)
    ap.add_argument("--dup-iou", type=float, default=0.7)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "export", "summary"])
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--data-root", default="")
    ap.add_argument("--split", default="", help="default: valid (MeViS: valid_u)")
    ap.add_argument("--meta-file", default="")
    ap.add_argument("--out", required=True)
    add_pool_args(ap)
    ap.add_argument(
        "--point-mode",
        choices=sorted(POINT_MODES),
        default="joint",
        help="joint: all clicks of an expression in one SAM3 session (default); separate: one session per click",
    )
    ap.add_argument("--allow-missing-words", action="store_true")
    ap.add_argument("--adapter", default="", help="override the config's verifier LoRA")
    ap.add_argument("--num-tube-frames", type=int, default=0, help="0 = the yaml's value")
    ap.add_argument("--gt", action="store_true", help="log candidate-pool recall against the GT")
    ap.add_argument("--limit", type=int, default=0, help="first N videos")
    ap.add_argument(
        "--ref", action="append", default=[], help="summary: 'name=evaluation json' of another run"
    )
    a = ap.parse_args(argv)
    a.split = a.split or DEFAULT_SPLIT[a.dataset]
    for k in ("data_root", "heat_dir", "out", "config", "categories"):
        if getattr(a, k):
            setattr(a, k, str(Path(getattr(a, k)).resolve()))
    if a.step == "run":
        for k in ("config", "data_root", "categories", "heat_dir"):
            if not getattr(a, k):
                raise SystemExit(f"run needs --{k.replace('_', '-')}")
        run(a)
    elif a.step == "export":
        raise SystemExit(export(a))
    else:
        summary(a)


if __name__ == "__main__":
    main()
