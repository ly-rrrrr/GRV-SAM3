# Data layout

All scripts read the benchmarks from `$VD` (default `data/video_datas/`) and ReasonVOS from `$RVROOT`
(default `data/ReasonVOS/`). Symlinks are fine. Frames, masks and annotations are not part of this
repository; download them from the official dataset pages.

```
data/
  video_datas/
    revos/                     # ReVOS: <source>/<video>/<frame>.jpg, meta_expressions_{train,valid}_.json,
                               #        mask_dict.json, mask_dict_foreground.json
    revos_prepared/            # ReVOS in the MeViS-style layout, used by Verify training only; built by
                               #        python tools/prepare_revos_mevis_layout.py
    mevis/{train,valid_u,valid}/   JPEGImages/<video>/, meta_expressions.json, mask_dict.json
    Ref-Youtube-VOS/{train,valid}/ JPEGImages/<video>/, meta_expressions*.json (+ Annotations/ and mask_dict.pkl for train)
    davis17/
      {train,valid}/JPEGImages/<video>/, {train,valid}/mask_dict.pkl
      meta_expressions/{train,valid}/meta_expressions.json
  ReasonVOS/                   # JPEGImages/, Annotations/, meta_expressions.json (zero-shot evaluation only)
  labels/                      # category words for Ground training (see below)
```

Notes

- ReVOS `type_id`: 0 = referring, 1 = reasoning, 2 = expressions without an annotated referent
  (scored by the official script as in the benchmark protocol).
- `revos_prepared` holds the same videos as `revos` (symlinks); only the file layout differs.
- MeViS `valid` has no public masks: `bash scripts/evaluate.sh mevis` with `SPLIT=valid` writes the
  predictions for the evaluation server; `valid_u` is scored locally.
- ReasonVOS is converted once to the runner's meta format
  (`python -m grv_sam3.pipeline.reasonvos prepare`); `scripts/evaluate.sh reasonvos` does this itself.

## Category labels for Ground training

Ground is trained with one category word per expression.

- ReVOS train: object-level words from `scripts/train/label_revos.sh` (one multimodal-API call per
  annotated object: red mask outline on 4 full frames + 2 target crops, up to two expressions of the
  object as hints, one singular basic-level noun). They are written to `work/labels/revos/`.
- Ref-YouTube-VOS train: the category annotated with each object in the dataset.
- MeViS / DAVIS17 train: per-expression words from a multimodal API with visual spot checks;
  expressions without an accepted word are not used.

`scripts/train/train_ground.sh data` reads these files from `data/labels/` (`GRV_LABELS=...` to change):

```
data/labels/
  mevis_davis_accepted.json   # {"records": [{"dataset", "video_id", "exp_id", "category", ...}]}
  revos_holdout.jsonl         # held-out ReVOS train videos, one {"video_id": ...} per line
  refytvos_holdout.jsonl      # held-out Ref-YouTube-VOS train videos
```

The held-out videos are excluded from training and used for the validation records of Ground.
