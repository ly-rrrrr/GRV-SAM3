#!/usr/bin/env bash
# Download everything GRV-SAM3 needs for inference into pretrained/:
#
#   pretrained/
#   ├── Qwen3-VL-4B-Instruct/   Qwen/Qwen3-VL-4B-Instruct (HuggingFace)
#   ├── sam3/sam3.pt            facebook/sam3 (HuggingFace, gated: request access on the model page,
#   │                           then run `hf auth login` once)
#   ├── grv_sam3.safetensors    GRV-SAM3 fine-tuned weights, one file (Google Drive)
#   └── GRV-SAM3/               the same weights unpacked into ground/ and verify/ (tools/unpack_weights.py)
#
#   bash scripts/download_weights.sh            # all three; parts already present are skipped
#   bash scripts/download_weights.sh grv        # only one part: qwen | sam3 | grv
#
# HF_ENDPOINT is honoured (e.g. a mirror). PY selects the python used to install missing tools.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
P=${PRETRAINED:-$ROOT/pretrained}
PY=${PY:-python}
GRV_GDRIVE_ID=${GRV_GDRIVE_ID:-1Ch9REyQFS-fmgcBqxfG-Wm-GvI19TQdL}
GRV_SHA256=07e95f5b12242a77ba964a651d36c1d06f18aed8496ccce3dd5021e180bf2617
mkdir -p "$P"

need() {  # need <command> <pip package>
  command -v "$1" >/dev/null 2>&1 || "$PY" -m pip install -q "$2"
}

hf_cli() {
  need hf "huggingface_hub[cli]>=0.34"
  hf "$@"
}

get_qwen() {
  if [[ -f "$P/Qwen3-VL-4B-Instruct/config.json" ]]; then echo "[qwen] present"; return; fi
  echo "[qwen] Qwen/Qwen3-VL-4B-Instruct -> $P/Qwen3-VL-4B-Instruct"
  hf_cli download Qwen/Qwen3-VL-4B-Instruct --local-dir "$P/Qwen3-VL-4B-Instruct"
}

get_sam3() {
  if [[ -f "$P/sam3/sam3.pt" ]]; then echo "[sam3] present"; return; fi
  echo "[sam3] facebook/sam3 -> $P/sam3/sam3.pt"
  hf_cli download facebook/sam3 sam3.pt --local-dir "$P/sam3" || {
    echo "[sam3] download failed: request access at https://huggingface.co/facebook/sam3 and run 'hf auth login'" >&2
    exit 1; }
}

get_grv() {
  if [[ -d "$P/GRV-SAM3/ground" && -d "$P/GRV-SAM3/verify" ]]; then  # unpack_weights.py renames it into place last
    echo "[grv] present"; return; fi
  local W="$P/grv_sam3.safetensors"
  if [[ ! -f "$W" ]]; then
    need gdown gdown
    echo "[grv] Google Drive $GRV_GDRIVE_ID -> $W"
    gdown "$GRV_GDRIVE_ID" -O "$W"
  fi
  echo "$GRV_SHA256  $W" | sha256sum -c --quiet - || { echo "[grv] checksum mismatch: delete $W and retry" >&2; exit 1; }
  [[ -f "$P/Qwen3-VL-4B-Instruct/config.json" ]] || get_qwen   # its processor is reused for ground/
  "$PY" "$ROOT/tools/unpack_weights.py" --weights "$W" --base "$P/Qwen3-VL-4B-Instruct" --out "$P/GRV-SAM3"
}

case "${1:-all}" in
  all)  get_qwen; get_sam3; get_grv ;;
  qwen) get_qwen ;;
  sam3) get_sam3 ;;
  grv)  get_grv ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
echo "[done] weights in $P"
