#!/usr/bin/env python3
"""Ground training data for the four training sets (ReVOS, Ref-YouTube-VOS, MeViS, DAVIS17).

Category words
  ReVOS            object-level labels (grv_sam3.labels.annotate): every expression takes the word of its
                   object; other objects with a different word are negatives (weight 3), with the same word
                   ignored (weight 0), without a word neither. Mixed multi-target expressions are skipped.
  Ref-YouTube-VOS  the category annotated with each object.
  MeViS / DAVIS17  per-expression words in <label-dir>/mevis_davis_accepted.json; expressions without a
                   word are not used.
Frames: M = 3 frames of the target's visible span. Each ReVOS train expression draws its own jittered
frames (--frame-jitter revos); the other sets use evenly spaced frames for copy 0. MeViS and DAVIS17
expressions are repeated 3 times with fresh frames. Videos listed in <label-dir>/{revos,refytvos}_holdout.jsonl
are held out (val.jsonl, monitor200.jsonl). A PNG consistency check guards the Ref-YouTube-VOS / DAVIS GT.

  python -m grv_sam3.labels.ground_data [--out work/ground/data]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

import numpy as np

from grv_sam3.data.gt import TrainSet, decode, normalize_rle
from grv_sam3.ground.common import CategoryNormalizer
from grv_sam3.labels.builder import Builder, area, load_api_categories, write_jsonl
from grv_sam3.paths import LABEL_DIR, REPO_ROOT, WORK_DIR

VIDEO_DATAS = os.environ.get("VD", str(REPO_ROOT / "data" / "video_datas"))


def load_object_words(path):
    """{(video_id, anno_id str): word} from the object-level labels jsonl (first ok record per object; broken lines skipped)."""
    words = {}
    for l in open(path, encoding="utf-8", errors="replace"):
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if r.get("status") == "ok" and r.get("category"):
            words.setdefault((str(r["video_id"]), str(r["anno_id"])), str(r["category"]))
    return words


def object_word_negatives(recs, obj_words, norm, stats):
    """Recompute _neg / _ign of ReVOS base records from the object word table (in place)."""
    for b in recs:
        vid = str(b["video_id"])
        tg = {x.strip() for x in str(b["obj_id"]).split(",")}
        group = b["target_group"]
        neg, ign = [], []
        for o in b["_obj_rles"]:
            if str(o) in tg:
                continue
            w = obj_words.get((vid, str(o)))
            if not w:
                stats["other_without_word"] += 1
                continue
            (ign if norm(w) == group else neg).append(o)
        stats["neg_before"] += len(b["_neg"])
        stats["ign_before"] += len(b["_ign"])
        b["_neg"], b["_ign"] = neg, ign
        stats["neg_after"] += len(neg)
        stats["ign_after"] += len(ign)
        stats["records"] += 1
        stats["records_with_neg_after"] += bool(neg)
        for t in tg:
            stats["target_has_object_word"] += (vid, t) in obj_words
            stats["targets"] += 1
    return recs


class GroundDataBuilder(Builder):
    """Records of the four training sets with their category words.

    revos_labels: per-expression ReVOS words (export of grv_sam3.labels.annotate);
    obj_words: {(video_id, anno_id): word} for ReVOS objects (recomputes negatives / ignored objects);
    frame_jitter: datasets whose train records get per-expression jittered frames.
    """

    def __init__(
        self, revos_labels: Path, obj_words: Dict, label_dir: Path = LABEL_DIR, frame_jitter: str = "revos"
    ):
        args = SimpleNamespace(frames=3, min_area=1, max_absent=4, seed=42)
        super().__init__(args, CategoryNormalizer({"bicycle": ["bike", "bicycle"]}))
        self.labels = defaultdict(dict)
        self.labels["revos"] = load_api_categories(Path(revos_labels))
        for r in json.loads((label_dir / "mevis_davis_accepted.json").read_text())["records"]:
            self.labels[r["dataset"]][(str(r["video_id"]), str(r["exp_id"]))] = r
        self.holdout = {}
        for n in ["revos", "refytvos"]:
            self.holdout[n] = {
                json.loads(l)["video_id"]
                for l in (label_dir / f"{n}_holdout.jsonl").read_text().splitlines()
                if l.strip()
            }
        self.checks = defaultdict(list)
        self.exclusions = []
        self._other_cache_video = None
        self._other_cache = {}
        self.obj_words = obj_words
        self.label_stats = Counter()
        self.jitter_sets = {x for x in frame_jitter.split(",") if x and x != "none"}
        self.target_used = {}

    def others_rle(self, b, ids, f):
        if not ids:
            return None
        video = (b["dataset"], b["video_id"])
        if video != self._other_cache_video:
            self._other_cache_video, self._other_cache = video, {}
        key = (tuple(sorted(ids)), f)
        if key not in self._other_cache:
            if b["dataset"] == "refytvos" and any(o not in b["_obj_rles"] for o in ids):
                result = super().others_rle(b, ids, f)
            else:
                from pycocotools import mask as cm

                rs = [
                    b["_obj_rles"][o][f] for o in ids if f < len(b["_obj_rles"][o]) and b["_obj_rles"][o][f]
                ]
                merged = cm.merge([dict(r, counts=r["counts"].encode("ascii")) for r in rs]) if rs else None
                result = normalize_rle(merged) if merged is not None and cm.area(merged) > 0 else None
            self._other_cache[key] = result
        return self._other_cache[key]

    def _base(self, name):
        ds = self.ds[name] = TrainSet(name, VIDEO_DATAS)
        st = self.stats[name]
        out = []
        by_vid = defaultdict(list)
        for vid, eid, e in ds.expressions():
            by_vid[vid].append((eid, e))
        for vi, (vid, exps) in enumerate(by_vid.items()):
            if name != "refytvos" and not any((vid, eid) in self.labels[name] for eid, _ in exps):
                st["skip_no_category"] += len(exps)
                continue
            err = ds.check_frames(vid)
            if err:
                raise ValueError(f"{name}/{vid}: {err}")
            frames, paths = ds.frames(vid), ds.frame_paths(vid)
            T = len(frames)
            tr = {eid: ds.target_rles(vid, eid) for eid, _ in exps}
            # DAVIS and Ref-YTVOS physical object IDs are palette labels, NOT
            # the global expression indices used only to fetch mask_dict GT.
            targets = {
                eid: [int(e["obj_id"])] if name in ["davis17", "refytvos"] else ds.target_ids(vid, eid)
                for eid, e in exps
            }
            obj_rles = {}
            for eid, _ in exps:
                for oid, seq in zip(targets[eid], tr[eid]):
                    obj_rles.setdefault(oid, seq)
            votes = defaultdict(Counter)
            labels = {}
            for eid, e in exps:
                if name == "refytvos":
                    cat = ds.object_categories(vid).get(targets[eid][0], "")
                else:
                    r = self.labels[name].get((vid, eid))
                    cat = r["category"] if r else ""
                    if r and r.get("expression", "").strip() != e.get("exp", "").strip():
                        raise ValueError(f"Expression mismatch: {name}/{vid}/{eid}")
                cat = " ".join(str(cat).strip().lower().split())
                # Normalize a true synonym without collapsing fine-grained nouns.
                if cat == "bike":
                    cat = "bicycle"
                labels[eid] = cat
                if cat:
                    for oid in targets[eid]:
                        votes[oid][self.norm(cat)] += 1
            cats = (
                {o: self.norm(c) for o, c in ds.object_categories(vid).items()}
                if name == "refytvos"
                else {o: next(iter(v)) for o, v in votes.items() if len(v) == 1}
            )
            st["conflicting_object_category_groups"] += sum(len(v) > 1 for v in votes.values())
            for eid, e in exps:
                cat = labels[eid]
                if not cat:
                    st["skip_no_category"] += 1
                    continue
                union = TrainSet.union_rles(tr[eid])
                union += [None] * (T - len(union))
                # Empty encoded RLEs and None both mean absent.
                union = [r if area(r) else None for r in union]
                vis = [i for i, r in enumerate(union) if r is not None]
                if not vis:
                    st["skip_no_visible_frame"] += 1
                    self.exclusions.append(
                        {
                            "dataset": name,
                            "video_id": vid,
                            "exp_id": eid,
                            "reason": "no_visible_gt",
                            "category": cat,
                        }
                    )
                    continue
                group = self.norm(cat)
                others = [o for o in (cats if name == "refytvos" else obj_rles) if o not in targets[eid]]
                split = "holdout" if vid in self.holdout.get(name, set()) else "train"
                out.append(
                    dict(
                        dataset=name,
                        video_id=vid,
                        exp_id=int(eid),
                        split=split,
                        expression=e["exp"].strip(),
                        category=cat,
                        target_group=group,
                        obj_id=",".join(map(str, targets[eid])),
                        _union=union,
                        _visible=vis,
                        _neg=[o for o in others if cats.get(o) is not None and cats[o] != group],
                        _ign=[o for o in others if cats.get(o) == group],
                        _frames=frames,
                        _paths=paths,
                        _obj_rles=obj_rles,
                        _T=T,
                    )
                )
                st["unknown_other_objects"] += sum(cats.get(o) is None for o in others)
                st["expressions_" + split] += 1
            if vi % 100 == 0:
                print(f"[data] {name} video {vi}/{len(by_vid)} accepted={len(out)}", flush=True)
        ds.free()
        return out

    def _record(self, b, k, used=None):
        r = super().record(b, k, used)
        if b["dataset"] in ["davis17", "refytvos"] and k == 0:
            for f, gt in zip(r["mask_frame_indices"], r["mask_rles"]):
                p = self.png(b, f)
                if p is None:
                    raise ValueError(f'Missing PNG: {b["dataset"]}/{b["video_id"]}/{f}')
                m = decode(gt).astype(bool)
                if m.shape != p.shape:
                    raise ValueError("GT / PNG dimensions differ")
                q = p == int(b["obj_id"])
                self.checks[b["dataset"]].append(float((m & q).sum()) / max(1, (m | q).sum()))
        return r

    def record(self, b, k, used=None):
        if k == 0 and b["dataset"] in self.jitter_sets and b.get("split") == "train":
            # Each train expression draws its own frames; expressions of one target avoid repeated frame sets.
            shared = self.target_used.setdefault((b["dataset"], b["video_id"], b["obj_id"]), set())
            r = self._record(b, 1, shared)
            r["sample_id"] = r["sample_id"].rsplit(":r", 1)[0] + ":r0"
            r["repeat_k"] = 0
            r["frame_sampling"] = "jittered_per_expression"
            self.label_stats["jittered_records"] += 1
            if used is not None:
                used.update(shared)
            return r
        return self._record(b, k, used)

    def base(self, name):
        out = self._base(name)
        if name == "revos":
            object_word_negatives(out, self.obj_words, self.norm, self.label_stats)
            s = self.label_stats
            print(f"[data] ReVOS negatives from object words: {dict(s)}", flush=True)
            if len(out) < 0.5 * len(self.labels["revos"]):
                raise SystemExit(
                    f"only {len(out)} ReVOS records accepted for {len(self.labels['revos'])} labelled "
                    "expressions: video / exp ids of the label file do not match the train meta"
                )
            if s["targets"] and s["target_has_object_word"] / s["targets"] < 0.95:
                raise SystemExit(
                    "<95% of ReVOS targets found in the object word table: "
                    "video / anno ids of the labels do not match the train meta"
                )
        return out


def _frame_diversity(unique):
    """ReVOS train targets with >1 expression: mean number of distinct frame triples per target."""
    from collections import defaultdict

    sets = defaultdict(list)
    for r in unique:
        if r["dataset"] == "revos":
            sets[(r["video_id"], r["obj_id"])].append(tuple(r["mask_frame_indices"]))
    multi = [v for v in sets.values() if len(v) > 1]
    if not multi:
        return None
    return dict(
        targets=len(multi),
        mean_expressions=round(sum(map(len, multi)) / len(multi), 2),
        mean_distinct_frame_sets=round(sum(len(set(v)) for v in multi) / len(multi), 2),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--revos-labels",
        default=str(WORK_DIR / "labels" / "revos" / "revos_labels.json"),
        help="per-expression ReVOS words (grv_sam3.labels.annotate export)",
    )
    ap.add_argument(
        "--object-words",
        default=str(WORK_DIR / "labels" / "revos" / "objects_labelled.jsonl"),
        help="object-level ReVOS labels (grv_sam3.labels.annotate label)",
    )
    ap.add_argument(
        "--label-dir", default=str(LABEL_DIR), help="MeViS / DAVIS words and held-out video lists"
    )
    ap.add_argument("--out", default=str(WORK_DIR / "ground" / "data"))
    ap.add_argument(
        "--frame-jitter",
        default="revos",
        help="datasets whose train records get per-expression jittered frames ('none' = evenly spaced frames for every record)",
    )
    a = ap.parse_args(argv)
    out = Path(a.out)
    if (out / "COMPLETE").exists():
        print(f"[data] {out} already complete")
        return 0
    start = time.time()
    obj_words = load_object_words(a.object_words)
    print(
        f"[data] object words: {len(obj_words)} objects, {len(set(obj_words.values()))} distinct words",
        flush=True,
    )
    b = GroundDataBuilder(Path(a.revos_labels), obj_words, Path(a.label_dir), a.frame_jitter)
    names = ["revos", "refytvos", "mevis", "davis17"]
    base = {n: b.base(n) for n in names}
    counts = {
        n: (
            len({r["video_id"] for r in base[n] if r["split"] == "train"}),
            sum(r["split"] == "train" for r in base[n]),
        )
        for n in names
    }
    fixed = {"revos": 1, "refytvos": 1, "mevis": 3, "davis17": 3}  # copies per expression
    rep = {
        n: {"videos": v, "expressions": e, "r": fixed[n], "samples": e * fixed[n]}
        for n, (v, e) in counts.items()
    }
    print("[data] unique counts and repeats:", rep, flush=True)
    train, val, unique = [], [], []
    for n in names:
        for ei, e in enumerate(base[n]):
            used = set()
            if e["split"] == "holdout":
                val.append(b.record(e, 0))
                continue
            for k in range(rep[n]["r"]):
                r = b.record(e, k, used)
                train.append(r)
                if k == 0:
                    unique.append(r)
            if ei % 1000 == 0:
                print(f"[data] materialize {n} {ei}/{len(base[n])}", flush=True)
        print(f"[data] materialized {n}: {dict(b.stats[n])}", flush=True)
    check = {
        n: {"frames": len(v), "below_0.9": sum(x < 0.9 for x in v), "mean_iou": float(np.mean(v))}
        for n, v in b.checks.items()
    }
    if any(not v or sum(x < 0.9 for x in v) / len(v) > 0.005 for v in b.checks.values()):
        raise ValueError(f"PNG consistency gate failed: {check}")
    assert not {(r["dataset"], r["video_id"]) for r in train} & {(r["dataset"], r["video_id"]) for r in val}
    rng = random.Random(42)
    rng.shuffle(train)
    rng.shuffle(val)
    monitor = []  # fixed 200-record monitor set from the held-out videos
    for n in ["revos", "refytvos"]:
        monitor += [r for r in val if r["dataset"] == n][:100]
    rng.shuffle(monitor)
    out.mkdir(parents=True, exist_ok=True)
    for f, rows in (
        ("train.jsonl", train),
        ("train_unique.jsonl", unique),
        ("val.jsonl", val),
        ("monitor200.jsonl", monitor),
    ):
        write_jsonl(out / f, rows)
    from PIL import Image

    smoke = []
    for n in names:
        rr = [r for r in unique if r["dataset"] == n]

        def pixels(r):
            with Image.open(r["frame_paths"][0]) as im:
                return im.width * im.height

        smoke += sorted(rr, key=pixels, reverse=True)[:2]
    write_jsonl(out / "smoke.jsonl", smoke)
    summary = dict(
        unique_train=counts,
        repeats=rep,
        train_records=len(train),
        val_records=len(val),
        monitor_records=len(monitor),
        stats={n: dict(b.stats[n]) for n in names},
        png_checks=check,
        revos_labels=dict(
            labels=str(a.revos_labels),
            object_words=str(a.object_words),
            frame_jitter=a.frame_jitter,
            stats=dict(b.label_stats),
            distinct_frame_sets_per_target=_frame_diversity(unique),
        ),
        seconds=round(time.time() - start, 1),
        excluded=b.exclusions,
    )
    summary = json.loads(
        json.dumps(summary, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    )
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (out / "COMPLETE").write_text("validated\n")
    print(
        json.dumps({k: v for k, v in summary.items() if k != "excluded"}, ensure_ascii=False, indent=2),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
