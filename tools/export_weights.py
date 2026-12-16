#!/usr/bin/env python3
"""Pack trained GRV-SAM3 checkpoints into one released weight file, grv_sam3.safetensors.

  python tools/export_weights.py --ground <Ground ckpt dir> --verify <Verify ckpt dir> --out grv_sam3.safetensors

The file holds only the fine-tuned parts; Qwen3-VL-4B-Instruct and SAM3 are downloaded separately.
  tensors   ground.lora.*   Ground LoRA          (from <ground>/lora/adapter_model.safetensors)
            ground.heads.*  Ground response decoder and summary modules (from <ground>/ground_heads.pt)
            verify.lora.*   Verify LoRA          (from <verify>/adapter_model.safetensors)
  metadata  LoRA configs of both adapters, the Ground hyper-parameters and the added <TGT> token.
tools/unpack_weights.py turns it back into the folders the code loads (pretrained/GRV-SAM3/{ground,verify}).
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

BASE_ID = "Qwen/Qwen3-VL-4B-Instruct"
FORMAT = "grv-sam3-weights-v1"


def lora_config(path):
    cfg = json.loads(Path(path).read_text())
    cfg["base_model_name_or_path"] = BASE_ID
    cfg["inference_mode"] = True
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--ground", required=True, help="Ground checkpoint dir (ground_config.json, ground_heads.pt, lora/)"
    )
    ap.add_argument(
        "--verify",
        required=True,
        help="Verify checkpoint dir (adapter_config.json, adapter_model.safetensors)",
    )
    ap.add_argument("--out", default="grv_sam3.safetensors")
    a = ap.parse_args()
    g, v, out = Path(a.ground), Path(a.verify), Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")

    tensors = {}
    for k, t in load_file(str(g / "lora" / "adapter_model.safetensors")).items():
        tensors["ground.lora." + k] = t
    heads = torch.load(g / "ground_heads.pt", map_location="cpu")
    bad = [k for k, t in heads.items() if not torch.is_tensor(t)]
    if bad:
        raise SystemExit(f"ground_heads.pt has non-tensor entries: {bad}")
    for k, t in heads.items():
        tensors["ground.heads." + k] = t
    for k, t in load_file(str(v / "adapter_model.safetensors")).items():
        tensors["verify.lora." + k] = t
    tensors = {k: t.detach().contiguous().clone() for k, t in tensors.items()}

    hp = json.loads((g / "ground_config.json").read_text())["hparams"]
    added = json.loads((g / "added_tokens.json").read_text()) if (g / "added_tokens.json").exists() else {}
    if added.get("<TGT>", hp["tgt_token_id"]) != hp["tgt_token_id"]:
        raise SystemExit("tokenizer <TGT> id differs from ground_config.json")
    meta = {
        "format": FORMAT,
        "base_model": BASE_ID,
        "tgt_token": "<TGT>",
        "tgt_token_id": str(hp["tgt_token_id"]),
        "ground_hparams": json.dumps(hp),
        "ground_lora_config": json.dumps(lora_config(g / "lora" / "adapter_config.json")),
        "verify_lora_config": json.dumps(lora_config(v / "adapter_config.json")),
    }
    for key, value in meta.items():
        if "/mnt/" in value or "/home/" in value:
            raise SystemExit(f"machine path left in {key}")
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=meta)
    print(f"[done] {out}  {out.stat().st_size / 2**20:.0f} MB  ({len(tensors)} tensors)")


if __name__ == "__main__":
    main()
