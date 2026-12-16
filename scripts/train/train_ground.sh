#!/usr/bin/env bash
# Ground: training data and training (joint MeViS / Ref-YouTube-VOS / DAVIS17 / ReVOS).
#
#   bash scripts/train/train_ground.sh data    build the records -> work/ground/data
#   bash scripts/train/train_ground.sh smoke   4-step training run on a few records
#   bash scripts/train/train_ground.sh train   full training -> work/ground/ckpt
#
# Recipe: LoRA r16 / alpha 32 on all language layers, response decoder on layer 12, 2 epochs, lr 1e-4,
# effective batch 8 (GPUs x gradient accumulation). The data step needs the ReVOS words of
# label_revos.sh and the files in data/labels (see docs/DATA.md).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
BASE=${BASE:-$ROOT/pretrained/Qwen3-VL-4B-Instruct}
DATA=$GRV_WORK/ground/data
OUT=$GRV_WORK/ground/ckpt

train() {
  local acc=$((8 / NGPU))
  CUDA_VISIBLE_DEVICES=$GPUS "$PY" -u -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
    -m grv_sam3.ground.train --model-path "$BASE" --num-train-epochs 2 --learning-rate 1e-4 --warmup-ratio 0.03 \
    --feature-layer 12 --lora-r 16 --lora-alpha 32 --lambda-mask 1 --lambda-cat 0.5 --max-grad-norm 1 \
    --bf16 --gradient-checkpointing --frame-cache "$GRV_WORK/frame_cache" --gradient-accumulation-steps "$acc" "$@"
}

case "${1:-}" in
  data)
    "$PY" -u -m grv_sam3.labels.ground_data --out "$DATA" 2>&1 | tee -a "$GRV_WORK/logs/ground_data.log" ;;
  smoke)
    test -f "$DATA/COMPLETE" || { echo "run the data step first" >&2; exit 2; }
    train --train-jsonl "$DATA/smoke.jsonl" --val-jsonl "$DATA/smoke.jsonl" --output-dir "$GRV_WORK/ground/smoke" \
      --max-steps 4 --logging-steps 1 --save-steps 4 --eval-steps 4 --max-val-samples 4 ;;
  train)
    test -f "$DATA/COMPLETE" || { echo "run the data step first" >&2; exit 2; }
    if [[ -n "$(ls -A "$OUT" 2>/dev/null)" ]]; then echo "$OUT is not empty; move it away first" >&2; exit 2; fi
    train --train-jsonl "$DATA/train.jsonl" --val-jsonl "$DATA/monitor200.jsonl" --output-dir "$OUT" \
      --logging-steps 10 --save-steps 500 --eval-steps 500 2>&1 | tee -a "$GRV_WORK/logs/ground_train.log" ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
