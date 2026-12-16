"""Point-seed tubes for every training expression, added to its text pool (no GT, no verifier).

Same seed rule as inference in "separate" mode (grv_sam3.pipeline.runner.point_seeds): response-map blobs
not covered by the text candidates, up to 2 blobs, each click tracked by SAM3, at most 3 new tubes.

  python -m grv_sam3.pools.point_pools plan
  python -m grv_sam3.pools.point_pools build --shard 0 --shards 2 [--smoke]
  python -m grv_sam3.pools.point_pools summary
"""

import argparse
import fcntl
import gc
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import grv_sam3.pools.text_pools as rp
from grv_sam3.paths import REPO_ROOT, SAM3_DMS_DIR, WORK_DIR
from grv_sam3.pipeline import runner as ml
from grv_sam3.data.gt import encode, list_stems
from grv_sam3.verify.validation import validate_heat
from grv_sam3.pools.text_pool_io import load_text_pool

PARAMS = dict(agg="max", abs_thr=0.5, rel_thr=0.6, coverage_thr=0.5, budget=2, max_new=3, dup_iou=0.7)

TEXT_POOLS = WORK_DIR / "text_pools"
GROUND_EXPORT = WORK_DIR / "ground_export" / "full"


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        raise ValueError(f"{out}/plan.json exists; remove it to plan again")
    source = TEXT_POOLS / "plan.json"
    m = json.loads(source.read_text())
    jobs = []
    skipped = []
    code = [
        Path(__file__),
        REPO_ROOT / "grv_sam3/pipeline/runner.py",
        REPO_ROOT / "grv_sam3/pools/text_pool_io.py",
    ]
    code += sorted((REPO_ROOT / "grv_sam3/recall").glob("*.py"))
    sig = dict(params=PARAMS, source_hashes={str(p.relative_to(REPO_ROOT)): rp.digest(p) for p in code})
    for j in m["jobs"]:
        if not Path(j["target"]).is_file():
            skipped.append({k: j[k] for k in ("key", "dataset", "video_id", "word", "expression_ids")})
            continue
        jobs.append(j)
    plan = dict(
        jobs=jobs,
        checkpoint=m["checkpoint"],
        signature=sig,
        source_plan_sha256=rp.digest(source),
        expressions=sum(len(j["expression_ids"]) for j in jobs),
        skipped_pools=len(skipped),
        skipped_expressions=sum(len(j["expression_ids"]) for j in skipped),
    )
    rp.atomic(out / "skipped_missing_text.json", skipped)
    rp.atomic(out / "plan.json", plan)
    print(
        {k: plan[k] for k in ("expressions", "skipped_pools", "skipped_expressions")},
        "available pools",
        len(jobs),
        flush=True,
    )


class LazyRecall:
    def __init__(self, m):
        self.m = m
        self.model = None

    @property
    def predictor(self):
        if self.model is None:
            from grv_sam3.recall.sam3_session import build_predictor

            self.model = build_predictor(str(SAM3_DMS_DIR), self.m["checkpoint"], 0)
        return self.model

    def clear(self):
        self.model = None
        gc.collect()
        import torch

        torch.cuda.empty_cache()


def valid_output(d, provenance, shape, length):
    if d.get("provenance") != provenance or d.get("status") != "ok":
        raise ValueError("Point output provenance/status mismatch")
    if len(d["rles"]) > PARAMS["max_new"]:
        raise ValueError("Point budget exceeded")
    from grv_sam3.data.gt import decode

    for seq in d["rles"].values():
        if len(seq) != length:
            raise ValueError("Point sequence length mismatch")
        for r in seq:
            if r is not None and list(decode(r).shape) != shape:
                raise ValueError("Point mask shape mismatch")


def build(a):
    import torch

    out = Path(a.out)
    m = json.loads((out / "plan.json").read_text())
    for p, h in m["signature"]["source_hashes"].items():
        if rp.digest(REPO_ROOT / p) != h:
            raise ValueError(f"code changed since planning: {p}")
    if rp.config(m["checkpoint"]) != m["jobs"][0]["signature"]:
        raise ValueError("SAM3 code or weights changed since planning")
    lock = (out / f"worker{a.shard}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = [j for j in m["jobs"] if int(j["key"], 16) % a.shards == a.shard]
    if a.smoke:
        picked = {}
        for j in jobs:
            if j["dataset"] not in picked:
                picked[j["dataset"]] = j
        jobs = list(picked.values())
    lazy = LazyRecall(m)
    pipe = SimpleNamespace(sam3_recall=lazy)
    params = SimpleNamespace(**PARAMS)
    total = sum(min(len(j["expression_ids"]), 1) if a.smoke else len(j["expression_ids"]) for j in jobs)
    n = 0
    errors = 0
    for j in jobs:
        if list_stems(j["video_dir"]) != j["frames"]:
            raise ValueError("Frame order changed")
        d = rp.read_pool(j["target"])
        if not rp.compatible(d, j):
            raise ValueError("Text pool provenance mismatch")
        cands, _ = load_text_pool(j["target"])
        text_hash = rp.digest(j["target"])
        eids = j["expression_ids"][:1] if a.smoke else j["expression_ids"]
        for eid in eids:
            n += 1
            t0 = time.monotonic()
            heat = GROUND_EXPORT / j["dataset"] / "npz" / j["video_id"] / f"{eid}.npz"
            dest = out / ("smoke" if a.smoke else "pools") / j["dataset"] / j["video_id"] / f"{eid}.json.gz"
            provenance = dict(
                signature=m["signature"],
                text_path=j["target"],
                text_sha256=text_hash,
                heat_path=str(heat),
                heat_sha256=rp.digest(heat),
                frames=j["frames"],
                exp_id=str(eid),
            )
            if dest.exists():
                valid_output(rp.read_pool(dest), provenance, j["hw"], len(j["frames"]))
                continue
            try:
                validate_heat(heat)
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    new, info = ml.point_seeds(
                        params,
                        pipe,
                        j["video_dir"],
                        cands,
                        heat,
                        {s: i for i, s in enumerate(j["frames"])},
                        j["word"],
                        True,
                    )
                if any(t < 0 or t >= len(j["frames"]) for tb in new for t in tb):
                    raise ValueError("Point frame out of range")
                result = dict(
                    status="ok",
                    video_id=j["video_id"],
                    exp_id=str(eid),
                    word=j["word"],
                    n_text=len(cands),
                    info=info,
                    provenance=provenance,
                    rles={
                        str(ml.POINT_BASE + k): [encode(tb.get(t)) for t in range(len(j["frames"]))]
                        for k, tb in enumerate(new)
                    },
                )
                valid_output(result, provenance, j["hw"], len(j["frames"]))
                rp.write_pool(dest, result)
                print(
                    f'[{n}/{total}] {j["dataset"]}/{j["video_id"]}/{eid} text={len(cands)} new={len(new)} seconds={time.monotonic()-t0:.1f}',
                    flush=True,
                )
            except Exception as exc:
                errors += 1
                with (out / f"errors_{a.shard}.jsonl").open("a") as f:
                    f.write(
                        json.dumps(dict(dataset=j["dataset"], video=j["video_id"], eid=eid, error=repr(exc)))
                        + "\n"
                    )
                print(f'[ERROR_PENDING] {j["video_id"]}/{eid}: {exc}', flush=True)
                if isinstance(exc, torch.OutOfMemoryError):
                    lazy.clear()
                else:
                    raise
    if errors:
        raise RuntimeError(f"{errors} expressions remain pending")
    if not a.smoke:
        rp.atomic(
            out / f"worker{a.shard}_COMPLETE.json",
            dict(expressions=total, plan_sha256=rp.digest(out / "plan.json")),
        )


def summary(a):
    root = Path(a.out)
    m = json.loads((root / "plan.json").read_text())
    counts = Counter()
    pending = []
    for j in m["jobs"]:
        for eid in j["expression_ids"]:
            p = root / "pools" / j["dataset"] / j["video_id"] / f"{eid}.json.gz"
            if not p.is_file():
                pending.append([j["dataset"], j["video_id"], eid])
                continue
            d = rp.read_pool(p)
            if d.get("status") != "ok" or d["provenance"]["signature"] != m["signature"]:
                raise ValueError(f"Invalid {p}")
            counts["completed"] += 1
            counts[j["dataset"]] += 1
            counts["new_tubes"] += len(d["rles"])
            counts["expressions_with_new"] += bool(d["rles"])
    result = dict(
        counts=counts,
        expected_expressions=m["expressions"],
        pending=len(pending),
        skipped_missing_text_pools=m["skipped_pools"],
        skipped_missing_text_expressions=m["skipped_expressions"],
    )
    rp.atomic(root / "summary.json", result)
    rp.atomic(root / "pending.json", pending)
    if not pending:
        (root / "COMPLETE").write_text("all expressions with a text pool are done\n")
    print(json.dumps(result, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["plan", "build", "summary"])
    p.add_argument("--out", default=str(WORK_DIR / "point_pools"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args(argv)
    if not 0 <= a.shard < a.shards:
        raise ValueError("Invalid shard")
    {"plan": lambda a: prepare(Path(a.out)), "build": build, "summary": summary}[a.stage](a)


if __name__ == "__main__":
    main()
