"""KMMLU Maritime Engineering with lm-eval-harness (5-shot, log-likelihood over A-D), one model
per call. Appends a row to reports/baselines/kmmlu.jsonl.

    python scripts/kmmlu.py --model Qwen/Qwen3.5-0.8B
    python scripts/kmmlu.py --model Qwen/Qwen3.5-2B --load-in-4bit
    python scripts/kmmlu.py --model <base> --load-in-4bit --adapter models/<run>/adapter
"""

import argparse
import json
import time
from pathlib import Path

TASK = "kmmlu_maritime_engineering"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fewshot", type=int, default=5)
    ap.add_argument("--batch-size", default="4")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--adapter", help="LoRA adapter from mrl.train.sft (double-quantized base)")
    ap.add_argument("--double-quant", action="store_true", help="NF4 with double quantization")
    ap.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    ap.add_argument("--out", type=Path, default=Path("reports/baselines/kmmlu.jsonl"))
    ap.add_argument("--per-item", type=Path, help="also write doc_id and acc per question (JSONL)")
    args = ap.parse_args()

    import lm_eval
    import torch

    from mrl.compat import allow_explicit_head_dim, avoid_math_sdpa_for_gqa

    allow_explicit_head_dim()  # Kanana-1.5-2.1B
    avoid_math_sdpa_for_gqa()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.load_in_4bit:
        # Transformers 5 takes 4-bit settings only as a quantization_config, which lm-eval's
        # model_args string cannot carry: load the model here and hand it over.
        from lm_eval.models.huggingface import HFLM
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=args.double_quant or bool(args.adapter),
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=quant, dtype=torch.bfloat16, device_map="cuda"
        )
        if args.adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, args.adapter).eval()
        lm = HFLM(
            pretrained=model,
            tokenizer=AutoTokenizer.from_pretrained(args.model),
            batch_size=args.batch_size,
        )
        model_spec, model_args = lm, None
    else:
        model_spec, model_args = "hf", f"pretrained={args.model},dtype={args.dtype}"
    res = lm_eval.simple_evaluate(
        model=model_spec,
        model_args=model_args,
        tasks=[TASK],
        num_fewshot=args.fewshot,
        batch_size=args.batch_size,
        limit=args.limit,
        device="cuda",
        log_samples=bool(args.per_item),
    )
    metrics = res["results"][TASK]
    if args.per_item:
        args.per_item.parent.mkdir(parents=True, exist_ok=True)
        with args.per_item.open("w", encoding="utf-8") as f:
            for s in sorted(res["samples"][TASK], key=lambda s: s["doc_id"]):
                f.write(json.dumps({"doc_id": s["doc_id"], "acc": s["acc"]}) + "\n")
    row = {
        "model": args.model,
        "quant": "nf4" if args.load_in_4bit else args.dtype,
        "adapter": args.adapter,
        "double_quant": args.double_quant or bool(args.adapter),
        "task": TASK,
        "fewshot": args.fewshot,
        "n": res["n-samples"][TASK]["effective"],
        "acc": round(metrics["acc,none"], 4),
        "acc_stderr": round(metrics["acc_stderr,none"], 4),
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "lm_eval": lm_eval.__version__,
    }
    if args.limit:
        row["limit"] = args.limit
    print(json.dumps(row, ensure_ascii=False))
    if not args.limit:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    from mrl.power import keep_awake

    with keep_awake():
        main()
