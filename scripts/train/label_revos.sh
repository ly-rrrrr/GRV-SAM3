#!/usr/bin/env bash
# Object-level category words for the ReVOS train split, from a multimodal model behind an
# OpenAI-compatible API. Each annotated object is labelled once from 4 frames + 2 crops, with up to two
# of its expressions as hints; every expression then takes the word of its object.
#
#   bash scripts/train/label_revos.sh objects          list the objects  -> work/labels/revos/objects.json
#   bash scripts/train/label_revos.sh label <model>    label them (resumable) -> objects_labelled.jsonl
#   bash scripts/train/label_revos.sh export           per-expression words -> revos_labels.json
#
# API: OPENAI_BASE_URL (endpoint) and OPENAI_API_KEY, from the environment or from ENV_FILE (KEY=value lines).
# WORKERS (4) sets parallel requests; LIMIT=N labels the first N objects only.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
REVOS=${REVOS:-$VD/revos}
D=$GRV_WORK/labels/revos
mkdir -p "$D"
case "${1:-}" in
  objects)
    "$PY" -m grv_sam3.labels.annotate objects --data-root "$REVOS" --out "$D/objects.json" ;;
  label)
    M=${2:?usage: label_revos.sh label <model name>}
    "$PY" -u -m grv_sam3.labels.annotate label --data-root "$REVOS" --objects "$D/objects.json" --model "$M" \
      --out "$D/objects_labelled.jsonl" --views-dir "$D/views" --workers "${WORKERS:-4}" \
      ${ENV_FILE:+--env-file "$ENV_FILE"} ${LIMIT:+--limit "$LIMIT"} 2>&1 | tee -a "$GRV_WORK/logs/label_revos.log" ;;
  export)
    "$PY" -m grv_sam3.labels.annotate export --data-root "$REVOS" --objects "$D/objects.json" \
      --labels "$D/objects_labelled.jsonl" --out "$D/revos_labels.json" ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
