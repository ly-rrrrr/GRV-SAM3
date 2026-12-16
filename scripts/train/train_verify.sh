#!/usr/bin/env bash
# Verify: candidate cache and training (joint MeViS / DAVIS17 / Ref-YouTube-VOS / ReVOS).
#
#   bash scripts/train/train_verify.sh cache   label every pooled candidate with its GT J -> work/verify/cache
#   bash scripts/train/train_verify.sh train   write work/verify/train.yaml and train -> work/verify/ckpt
#
# Recipe: configs/verify/train.yaml (LoRA r16 / alpha 32, 1 epoch over video-balanced draws, lr 1e-5).
# GRAD_ACCUM (1) is per GPU; the effective batch is GPUs x GRAD_ACCUM. Training resumes automatically.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

case "${1:-}" in
  cache)
    for d in mevis davis17 refytvos revos; do
      "$PY" -u -m grv_sam3.pools.verify_cache --dataset "$d" 2>&1 | tee -a "$GRV_WORK/logs/verify_cache_$d.log"
    done ;;
  train)
    "$PY" -m grv_sam3.pools.verify_config --grad-accum "${GRAD_ACCUM:-1}"
    if [[ -f "$GRV_WORK/verify/ckpt/COMPLETE" ]]; then echo "training already complete"; exit 0; fi
    CUDA_VISIBLE_DEVICES=$GPUS "$PY" -u -m torch.distributed.run --standalone --nproc_per_node="$NGPU" \
      -m grv_sam3.verify.train --config "$GRV_WORK/verify/train.yaml" --auto-resume 2>&1 | tee -a "$GRV_WORK/logs/verify_train.log"
    test -f "$GRV_WORK/verify/ckpt/final/run_stats.json"
    touch "$GRV_WORK/verify/ckpt/COMPLETE" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
