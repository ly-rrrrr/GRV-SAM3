#!/usr/bin/env bash
# Train GRV-SAM3 from Qwen3-VL-4B-Instruct and SAM3. Stages, in order:
#
#   bash train.sh labels <model>   ReVOS object-level category words from a multimodal API
#   bash train.sh ground           Ground training data and training
#   bash train.sh pools            Ground outputs and SAM3 candidate pools of the training expressions
#   bash train.sh verify           verifier candidate cache and training
#   bash train.sh pack             one weight file (pretrained/grv_sam3.safetensors), unpacked to pretrained/GRV-SAM3
#
# GPUS (0,1), VD (data/video_datas) and GRV_WORK (work) apply to every stage; scripts/train/*.sh run
# single steps. Each stage resumes from finished work.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
S=$ROOT/scripts/train
WORK=${GRV_WORK:-$ROOT/work}
PY=${PY:-python}

case "${1:-}" in
  labels)
    M=${2:?usage: train.sh labels <api model name>}
    bash "$S/label_revos.sh" objects
    bash "$S/label_revos.sh" label "$M"
    bash "$S/label_revos.sh" export ;;
  ground)
    bash "$S/train_ground.sh" data
    bash "$S/train_ground.sh" train ;;
  pools)
    bash "$S/build_pools.sh" all ;;
  verify)
    bash "$S/train_verify.sh" cache
    bash "$S/train_verify.sh" train ;;
  pack)
    cd "$ROOT"
    "$PY" tools/export_weights.py --ground "${GROUND:?set GROUND to the Ground checkpoint dir}" \
      --verify "${VERIFY:-$WORK/verify/ckpt/final}" --out pretrained/grv_sam3.safetensors
    "$PY" tools/unpack_weights.py --weights pretrained/grv_sam3.safetensors \
      --base "${BASE:-pretrained/Qwen3-VL-4B-Instruct}" --out pretrained/GRV-SAM3 ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
