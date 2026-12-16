#!/usr/bin/env bash
# Candidate pools of the training expressions, the input of verifier training. Steps run in order and
# resume from finished work; each one shards over GPUS.
#
#   bash scripts/train/build_pools.sh ground   Ground word + response map of every training expression
#                                              (checkpoint: GROUND_CKPT, or the lowest monitor loss in work/ground/ckpt)
#   bash scripts/train/build_pools.sh text     SAM3-DMS concept recall per (video, word)
#   bash scripts/train/build_pools.sh points   point prompts from the response map, propagated with SAM3
#   bash scripts/train/build_pools.sh all      the three steps
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export SAM3_CKPT=${SAM3_CKPT:-$ROOT/pretrained/sam3/sam3.pt}

ground() {
  "$PY" -u -m grv_sam3.pools.export_ground plan
  for mode in smoke full; do  # smoke = 2 expressions per dataset first
    local limit=(); [[ $mode == smoke ]] && limit=(--limit 2)
    SHARD_FLAG=part run_shards "ground_export_$mode" grv_sam3.pools.export_ground worker "${limit[@]}"
    "$PY" -u -m grv_sam3.pools.export_ground collect --parts "$NGPU" "${limit[@]}"
  done
}
text() {
  "$PY" -u -m grv_sam3.pools.text_pools plan
  run_shards text_pools grv_sam3.pools.text_pools build
  "$PY" -u -m grv_sam3.pools.text_pools index
}
points() {
  [[ -f "$GRV_WORK/point_pools/plan.json" ]] || "$PY" -u -m grv_sam3.pools.point_pools plan
  run_shards point_pools grv_sam3.pools.point_pools build
  "$PY" -u -m grv_sam3.pools.point_pools summary
}

case "${1:-}" in
  ground) ground ;;
  text) text ;;
  points) points ;;
  all) ground; text; points ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
