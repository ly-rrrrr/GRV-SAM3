# shellcheck shell=bash
# Shared settings of the training scripts (sourced, not run).
#   GPUS  comma-separated GPU ids [0,1]     VD  video datasets root [data/video_datas]
#   PY    python interpreter [python]       GRV_WORK  intermediate outputs [work]
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT" || exit 1
PY=${PY:-python}
GPUS=${GPUS:-0,1}
export VD=${VD:-$ROOT/data/video_datas}
export GRV_WORK=${GRV_WORK:-$ROOT/work}
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
IFS=, read -r -a GPU_LIST <<< "$GPUS"
NGPU=${#GPU_LIST[@]}
mkdir -p "$GRV_WORK/logs"

# run_shards <log name> <python module> [args...]: one shard per GPU, each with --shard i --shards N
# (or --part i --parts N when SHARD_FLAG=part); fails if any shard fails.
run_shards() {
  local name=$1; shift
  local flag=${SHARD_FLAG:-shard} pids=() i status=0
  for i in "${!GPU_LIST[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPU_LIST[$i]} "$PY" -u -m "$@" "--$flag" "$i" "--${flag}s" "$NGPU" \
      > "$GRV_WORK/logs/${name}_$i.log" 2>&1 &
    pids+=($!)
  done
  for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "[$name] shard $i failed, see $GRV_WORK/logs/${name}_$i.log" >&2; status=1; }; done
  return $status
}
