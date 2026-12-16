#!/usr/bin/env bash
# Evaluate GRV-SAM3 on one or more benchmarks.
#
#   bash test.sh                       all five benchmarks
#   bash test.sh revos davis17         selected benchmarks
#   LIMIT=3 bash test.sh davis17       smoke test on the first 3 videos
#
# Benchmarks: revos | mevis | refytvos | davis17 | reasonvos. Settings (CKPT, SAM3_CKPT, VD, RVROOT,
# SPLIT, GPU, LIMIT, PY) are passed to scripts/evaluate.sh.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SETS=("$@")
[[ ${#SETS[@]} -gt 0 ]] || SETS=(revos mevis refytvos davis17 reasonvos)
for ds in "${SETS[@]}"; do
  echo "==> $ds"
  bash "$ROOT/scripts/evaluate.sh" "$ds" all
done
