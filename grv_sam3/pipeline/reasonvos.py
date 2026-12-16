#!/usr/bin/env python3
"""ReasonVOS helpers for the runner: build the meta file once, and summarise a finished run.

python -m grv_sam3.pipeline.reasonvos prepare --data-root <ReasonVOS> --out <dir>   # CPU; writes <dir>/meta.json
python -m grv_sam3.pipeline.runner run --dataset reasonvos --data-root <ReasonVOS> --meta-file <dir>/meta.json ...
python -m grv_sam3.eval.reasonvos --data-root <ReasonVOS> --pred-path <dir>/final --out <dir>/final/eval_reasonvos.json
python -m grv_sam3.pipeline.reasonvos summary --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

from grv_sam3.data import reasonvos as D
from grv_sam3.pipeline.runner import NAMES, POINT_BASE


def prepare(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    errors, warns, st = D.check(a.data_root)
    L = [
        "# ReasonVOS data check",
        "",
        f"- data root: `{Path(a.data_root).resolve()}`",
        f"- videos {st['videos']}, expressions {st['expressions']}, objects (Annotations) {st.get('objects', 0)}",
        f"- sources: {st['sources']}",
        f"- sentence / phrase (is_sent): {st['is_sent']}",
        f"- longest video {st['max_frames']} frames; GT frames {st['gt_frames']}; objects annotated on a subset of frames {st['gt_subset_frames']}",
        f"- videos whose meta frames differ from the JPEGs: {st['frames_ne_meta']} (predictions cover all JPEGs, as in VideoLISA)",
        "",
    ]
    if (st["videos"], st["expressions"]) != (91, 458):
        warns.insert(
            0,
            f"found {st['videos']} videos / {st['expressions']} expressions, expected 91 / 458; check the downloaded release",
        )
    L += (
        [f"## Errors {len(errors)}", ""]
        + [f"- {e}" for e in errors[:100]]
        + ["", f"## Warnings {len(warns)}", ""]
        + [f"- {w}" for w in warns[:100]]
    )
    (out / "check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:9]))
    if errors:
        print(
            f"[prepare] {len(errors)} errors, see {out / 'check.md'}; meta.json not written", file=sys.stderr
        )
        return 1
    meta = D.normalize(a.data_root)
    p = out / "meta.json"
    if p.is_file() and json.loads(p.read_text(encoding="utf-8")) != meta:
        print(
            f"[prepare] {p} exists with different content (data changed?); remove it and rerun",
            file=sys.stderr,
        )
        return 1
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[prepare] OK -> {p} ({len(warns)} warnings in check.md)")
    return 0


def summary(a) -> None:
    out = Path(a.out)
    L = [
        "# ReasonVOS (VideoLISA evaluation protocol, zero-shot)",
        "",
        "| Run | J | F | J&F | sentence J&F | phrase J&F | n |",
        "|---|---|---|---|---|---|---|",
    ]
    by_src = {}
    for row in ("words", "final"):
        label = NAMES[row]
        p = out / row / "eval_reasonvos.json"
        if not p.is_file():
            L.append(f"| {label} | not found: {p} | | | | | |")
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        s, ph = r["by_is_sent"]["sentence"], r["by_is_sent"]["phrase"]
        L.append(
            f"| {label} | {r['J']:.2f} | {r['F']:.2f} | **{r['J&F']:.2f}** | {s.get('J&F', '-')} | "
            f"{ph.get('J&F', '-')} | {r['n_unique_results']} |"
        )
        by_src[row] = r["by_source"]
        if r.get("missing_frames_scored_empty"):
            L.append(
                f"| {row}: {len(r['missing_frames_scored_empty'])} expressions with missing frames scored as empty | | | | | | |"
            )
    if by_src:
        srcs = sorted({s for v in by_src.values() for s in v})
        L += [
            "",
            "By source (J&F):",
            "",
            "| Run | " + " | ".join(f"{s} ({by_src[next(iter(by_src))][s]['n']})" for s in srcs) + " |",
            "|---|" + "---|" * len(srcs),
        ]
        for row, v in by_src.items():
            L.append(f"| {row} | " + " | ".join(str(v[s].get("J&F", "-")) for s in srcs) + " |")
    sp = out / "scores.jsonl"
    if sp.is_file():
        rs = [json.loads(l) for l in sp.read_text(encoding="utf-8").splitlines() if l.strip()]
        n = len(rs)
        ks = collections.Counter(int(r["num_targets"]) for r in rs)
        trig = sum(1 for r in rs if r.get("point_ids"))
        picked = sum(1 for r in rs if any(i >= POINT_BASE for i in r["final_selected"]))
        L += [
            "",
            f"- {n} expressions; num_targets distribution {dict(sorted(ks.items()))}. "
            "Each ReasonVOS expression has one target; for k>1 the output is the union of k candidates.",
            f"- point tubes added: {trig}; point tube selected: {picked}; empty concept recall: {sum(1 for r in rs if not r['cand_ids'])}.",
        ]
        if rs and "pool_j_words" in rs[0]:
            b = np.array([r["pool_j_words"] for r in rs], dtype=float)
            p = np.array([r["pool_j_final"] for r in rs], dtype=float)
            L.append(
                f"- pool Recall@0.5: {100 * np.nanmean(b >= 0.5):.2f}% → {100 * np.nanmean(p >= 0.5):.2f}%; "
                f"mean best-candidate J (oracle): {100 * np.nanmean(b):.2f} → {100 * np.nanmean(p):.2f}."
            )
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "summary"])
    ap.add_argument("--data-root", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.step == "prepare":
        return prepare(a)
    summary(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
