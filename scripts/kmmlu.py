"""KMMLU Maritime Engineering with lm-eval-harness (5-shot, log-likelihood over A-D), one model
per call. Appends a row to reports/baselines/kmmlu.jsonl.

    python scripts/kmmlu.py --model Qwen/Qwen3.5-0.8B
    python scripts/kmmlu.py --model Qwen/Qwen3.5-2B --load-in-4bit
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
    ap.add_argument("--limit", type=int, help="first N questions only (smoke test)")
    ap.add_argument("--out", type=Path, default=Path("reports/baselines/kmmlu.jsonl"))
    args = ap.parse_args()

    import lm_eval
    import torch

    model_args = f"pretrained={args.model},dtype={args.dtype}"
    if args.load_in_4bit:
        model_args += ",load_in_4bit=True,bnb_4bit_compute_dtype=bfloat16,bnb_4bit_quant_type=nf4"
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    res = lm_eval.simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=[TASK],
        num_fewshot=args.fewshot,
        batch_size=args.batch_size,
        limit=args.limit,
        device="cuda",
    )
    metrics = res["results"][TASK]
    row = {
        "model": args.model,
        "quant": "nf4" if args.load_in_4bit else args.dtype,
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
    main()
