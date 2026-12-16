#!/usr/bin/env python3
"""Unpack grv_sam3.safetensors into the folders the code loads.

  python tools/unpack_weights.py --weights pretrained/grv_sam3.safetensors \
      --base pretrained/Qwen3-VL-4B-Instruct --out pretrained/GRV-SAM3

  pretrained/GRV-SAM3/
    ground/  adapter_config.json  adapter_model.safetensors  ground_heads.safetensors  ground_config.json
             + processor files of the base model with the added <TGT> token
    verify/  adapter_config.json  adapter_model.safetensors
"""

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

FORMAT = "grv-sam3-weights-v1"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--base", required=True, help="Qwen3-VL-4B-Instruct dir (its processor is reused)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    final = Path(a.out)
    if final.exists():
        raise SystemExit(f"{final} exists; remove it first")
    out = final.with_name(final.name + ".incomplete")  # renamed to --out once everything is written
    shutil.rmtree(out, ignore_errors=True)
    parts = {"ground.lora.": {}, "ground.heads.": {}, "verify.lora.": {}}
    with safe_open(a.weights, framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise SystemExit(f"{a.weights} is not a GRV-SAM3 weight file")
        for k in f.keys():
            prefix = next(p for p in parts if k.startswith(p))
            parts[prefix][k[len(prefix) :]] = f.get_tensor(k)

    for name in ("ground", "verify"):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        save_file(parts[f"{name}.lora."], str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(json.dumps(json.loads(meta[f"{name}_lora_config"]), indent=2))
    save_file(parts["ground.heads."], str(out / "ground" / "ground_heads.safetensors"))
    (out / "ground" / "ground_config.json").write_text(
        json.dumps(
            {"base_model": meta["base_model"], "hparams": json.loads(meta["ground_hparams"])}, indent=2
        )
    )

    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(a.base)
    tok, tgt, tgt_id = proc.tokenizer, meta["tgt_token"], int(meta["tgt_token_id"])
    if tgt not in tok.get_vocab():
        tok.add_special_tokens({"additional_special_tokens": [tgt]})
    if tok.convert_tokens_to_ids(tgt) != tgt_id:
        raise SystemExit(
            f"{tgt} got id {tok.convert_tokens_to_ids(tgt)}, expected {tgt_id}: wrong base tokenizer?"
        )
    proc.save_pretrained(str(out / "ground"))
    out.rename(final)
    print(f"[done] {final}/ground and {final}/verify")


if __name__ == "__main__":
    main()
