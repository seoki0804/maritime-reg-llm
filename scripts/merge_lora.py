"""Merge a LoRA adapter into the bf16 base and save the result, for the M7 comparison of LoRAs
served per request with a merged model (scripts/serve_vllm.sh with MERGED=<out>). Runs on the
CPU. The adapter was trained on a 4-bit NF4 base, so the merged bf16 weights are not exactly the
model that was trained; mrl.serve.bench scores both.

    python scripts/merge_lora.py --adapter models/<run>/adapter --out models/<run>-merged
"""

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kakaocorp/kanana-1.5-2.1b-instruct-2505")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from mrl.compat import allow_explicit_head_dim

    allow_explicit_head_dim()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.model).save_pretrained(args.out)
    print(f"merged {args.adapter} into {args.model}: {args.out}")


if __name__ == "__main__":
    main()
