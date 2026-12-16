#!/usr/bin/env bash
# GRV-SAM3 inference and evaluation on one benchmark (single GPU).
#
#   bash scripts/evaluate.sh <dataset> [step]
#     dataset: revos | mevis | refytvos | davis17 | reasonvos
#     step:    all (default) | ground | run | eval
#
#   ground : Ground -> one concept word and one response map per expression (3 frames)
#   run    : SAM3-DMS concept recall (top-24, keep 7) + point prompts from the response map (propagated
#            jointly); Verify scores every candidate on 4 frames; the top num_targets candidates are kept
#            (counting prompt on the frozen backbone)
#   eval   : official metric of each benchmark, for the concept-recall-only output (words/) and the full
#            output (final/)
#
# Environment (defaults in brackets)
#   BASE       Qwen3-VL-4B-Instruct [pretrained/Qwen3-VL-4B-Instruct]
#   CKPT       GRV-SAM3 weights, ground/ and verify/ [pretrained/GRV-SAM3]
#   SAM3_CKPT  SAM3 checkpoint [pretrained/sam3/sam3.pt]
#   VD         root holding revos/ mevis/ Ref-Youtube-VOS/ davis17/ [data/video_datas]
#   RVROOT     ReasonVOS root [data/ReasonVOS]
#   SPLIT      split [valid; MeViS: valid_u; ReasonVOS: test]
#   OUT        output dir [outputs/<dataset>_<split>]
#   GPU        GPU id [0];  LIMIT=N runs the first N videos only (smoke test)
#   PY         python interpreter [python]
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DS=${1:?usage: evaluate.sh <revos|mevis|refytvos|davis17|reasonvos> [all|ground|run|eval]}
STEP=${2:-all}
PY=${PY:-python}
BASE=${BASE:-$ROOT/pretrained/Qwen3-VL-4B-Instruct}
CKPT=${CKPT:-$ROOT/pretrained/GRV-SAM3}
SAM3_CKPT=${SAM3_CKPT:-$ROOT/pretrained/sam3/sam3.pt}
VD=${VD:-$ROOT/data/video_datas}
RVROOT=${RVROOT:-$ROOT/data/ReasonVOS}
GPU=${GPU:-0}
case "$DS" in
  revos)     SPLIT=${SPLIT:-valid};   DATA=$VD/revos;           FRAMES=$DATA;                   META=$DATA/meta_expressions_valid_.json ;;
  mevis)     SPLIT=${SPLIT:-valid_u}; DATA=$VD/mevis;           FRAMES=$DATA/$SPLIT/JPEGImages; META=$DATA/$SPLIT/meta_expressions.json ;;
  refytvos)  SPLIT=${SPLIT:-valid};   DATA=$VD/Ref-Youtube-VOS; FRAMES=$DATA/$SPLIT/JPEGImages; META=$DATA/$SPLIT/meta_expressions_challenge.json ;;
  davis17)   SPLIT=${SPLIT:-valid};   DATA=$VD/davis17;         FRAMES=$DATA/$SPLIT/JPEGImages; META=$DATA/meta_expressions/$SPLIT/meta_expressions.json ;;
  reasonvos) SPLIT=${SPLIT:-test};    DATA=$RVROOT;             FRAMES=$DATA/JPEGImages;        META="" ;;
  *) echo "unknown dataset $DS" >&2; exit 2 ;;
esac
OUT=${OUT:-$ROOT/outputs/${DS}_${SPLIT}}
mkdir -p "$OUT/ground"
OUT=$(cd "$OUT" && pwd)
export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
for p in "$BASE/config.json" "$CKPT/ground/ground_config.json" "$CKPT/verify/adapter_config.json" "$SAM3_CKPT"; do
  [[ -e "$p" ]] || { echo "missing $p (run: bash scripts/download_weights.sh)" >&2; exit 1; }
done

if [[ "$DS" == reasonvos ]]; then  # ReasonVOS: write its expressions in the runner's meta format once
  META=$OUT/meta.json
  [[ -f "$META" ]] || "$PY" -m grv_sam3.pipeline.reasonvos prepare --data-root "$DATA" --out "$OUT"
fi
SPLITARG=(); [[ "$DS" != reasonvos ]] && SPLITARG=(--split "$SPLIT")

limit_samples() {  # LIMIT videos -> number of expressions for grv_sam3.ground.predict
  [[ -n "${LIMIT:-}" ]] || return 0
  "$PY" -c 'import json,sys; v=json.load(open(sys.argv[1]))["videos"]; print(sum(len(v[k]["expressions"]) for k in sorted(v)[:int(sys.argv[2])]))' "$META" "$LIMIT"
}

step_ground() {
  local n; n=$(limit_samples)
  "$PY" -u -m grv_sam3.ground.predict --model-path "$BASE" --ckpt "$CKPT/ground" \
    --data-root "$FRAMES" --expression-file "$META" --frames-per-sample 3 \
    --output-json "$OUT/ground/categories.json" --heat-dir "$OUT/ground/npz" --frame-cache "$OUT/ground/frame_cache" \
    --bf16 --device-map '' --save-every 25 --resume ${n:+--max-samples $n} 2>&1 | tee -a "$OUT/ground/predict.log"
}

step_run() {
  "$PY" -u -m grv_sam3.pipeline.runner run --dataset "$DS" "${SPLITARG[@]}" \
    --config configs/inference.yaml --data-root "$DATA" --meta-file "$META" \
    --categories "$OUT/ground/categories.json" --heat-dir "$OUT/ground/npz" \
    --base-mllm "$BASE" --adapter "$CKPT/verify" --sam3-checkpoint "$SAM3_CKPT" --num-tube-frames 4 \
    --recall-cache-gb 1 --out "$OUT" ${LIMIT:+--limit "$LIMIT" --allow-missing-words} 2>&1 | tee -a "$OUT/run.log"
}

step_eval() {
  if [[ "$DS" == revos || "$DS" == mevis ]]; then
    "$PY" -m grv_sam3.pipeline.runner export --dataset "$DS" "${SPLITARG[@]}" --data-root "$DATA" --meta-file "$META" --out "$OUT"
  fi
  for row in words final; do  # words = concept recall only; final = full GRV-SAM3
    [[ -d "$OUT/$row" ]] || continue
    case "$DS" in
      revos)
        "$PY" -m grv_sam3.eval.revos "$OUT/$row/results.json" --exp_path "$META" --mask_path "$DATA/mask_dict.json" \
          --foreground_mask_path "$DATA/mask_dict_foreground.json" --save_json_name revos_valid.json \
          --save_csv_name revos_valid.csv --workers 8 ;;
      mevis)
        if [[ -f "$DATA/$SPLIT/mask_dict.json" ]]; then
          "$PY" -m grv_sam3.eval.mevis "$OUT/$row/results.json" --mevis_exp_path "$META" \
            --mevis_mask_path "$DATA/$SPLIT/mask_dict.json" --save_name "mevis_${SPLIT}.json"
        else
          echo "[eval] MeViS $SPLIT has no public GT: submit $OUT/$row to the evaluation server"
        fi ;;
      refytvos)
        "$PY" -m grv_sam3.eval.refytvos --pred_root "$OUT/$row" --data_root "$DATA" --split "$SPLIT" --meta_file "$META" ;;
      davis17)
        "$PY" -m grv_sam3.eval.davis17 --pred_root "$OUT/$row" --meta_path "$META" --mask_dict_path "$DATA/$SPLIT/mask_dict.pkl" ;;
      reasonvos)
        "$PY" -m grv_sam3.eval.reasonvos --data-root "$DATA" --pred-path "$OUT/$row" --out "$OUT/$row/eval_reasonvos.json" --workers 8 ;;
    esac
  done
}

case "$STEP" in
  ground) step_ground ;;
  run) step_run ;;
  eval) step_eval ;;
  all) step_ground && step_run && step_eval ;;
  *) echo "unknown step $STEP" >&2; exit 2 ;;
esac
