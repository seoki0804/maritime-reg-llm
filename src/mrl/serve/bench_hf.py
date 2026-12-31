"""The M4 to M6 evaluation path as a server would run it, for comparison with vLLM: Transformers
with a 4-bit NF4 base and the PEFT adapter (mrl.exams.evaluate.load_model), one request at a time,
the same prompts and greedy decoding as mrl.serve.bench. Writes a row to the same report.

    python -m mrl.serve.bench_hf --adapter models/<run>/adapter --limit 30
"""

import argparse
import json
import statistics
import threading
import time
from collections import defaultdict
from pathlib import Path

from mrl.serve.bench import pct
from mrl.train.format import user_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kakaocorp/kanana-1.5-2.1b-instruct-2505")
    ap.add_argument("--adapter")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--date", default="2025-12-31")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--label", default="transformers-nf4-peft")
    ap.add_argument("--out", type=Path, default=Path("reports/serve/bench.jsonl"))
    args = ap.parse_args()

    import torch
    from kiwipiepy import Kiwi
    from transformers import TextIteratorStreamer

    from mrl.exams.evaluate import load_model
    from mrl.retrieval.search import KEEP_TAGS
    from mrl.train.evaluate import OPEN_METRICS, score_open

    kiwi = Kiwi()

    def tokenize(text: str) -> list[str]:
        return [t.form for t in kiwi.tokenize(text) if t.tag.split("-")[0] in KEEP_TAGS]

    with Path(f"data/index/chunks_{args.date}.jsonl").open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    text_of = {c["id"]: c["text"] for c in chunks}
    article = defaultdict(str)
    for c in chunks:
        article[c["ref"]] += c["text"] + "\n"
    with Path(f"data/sft/{args.set}.jsonl").open(encoding="utf-8") as f:
        items = [it for it in map(json.loads, f) if it["type"] != "mcq"][: args.limit]

    model, tok = load_model(args.model, True, args.adapter, double_quant=True)
    torch.cuda.reset_peak_memory_stats()

    def run(it: dict) -> dict:
        articles = [text_of[c] for c in it["retrieved"][:5]]
        messages = [{"role": "user", "content": user_text(it, articles)}]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        out = {}

        def gen():
            with torch.no_grad():
                out["ids"] = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=args.max_tokens,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    streamer=streamer,
                )

        start = time.perf_counter()
        thread = threading.Thread(target=gen)
        thread.start()
        first, parts = None, []
        for piece in streamer:
            if piece:
                first = first or time.perf_counter()
                parts.append(piece)
        thread.join()
        end = time.perf_counter()
        n_out = out["ids"].shape[1] - ids.shape[1]
        return {
            "output": "".join(parts),
            "prompt_tokens": ids.shape[1],
            "completion_tokens": n_out,
            "ttft": (first or end) - start,
            "latency": end - start,
            "decode_tok_s": (n_out - 1) / (end - first) if first and n_out > 1 else 0.0,
        }

    run(items[0])  # warm-up
    start = time.perf_counter()
    rows = [run(it) for it in items]
    wall = time.perf_counter() - start
    scores = [score_open(it, r["output"], article[it["gold"][0]], tokenize)
              for it, r in zip(items, rows, strict=True)]  # fmt: skip
    row = {
        "label": args.label,
        "models": "unified" if args.adapter else "base",
        "concurrency": 1,
        "n": len(rows),
        "errors": 0,
        "wall_s": round(wall, 1),
        "req_per_s": round(len(rows) / wall, 3),
        "out_tok_per_s": round(sum(r["completion_tokens"] for r in rows) / wall, 1),
        "ttft_p50": round(statistics.median(r["ttft"] for r in rows), 3),
        "ttft_p95": round(pct([r["ttft"] for r in rows], 0.95), 3),
        "latency_p50": round(statistics.median(r["latency"] for r in rows), 2),
        "latency_p95": round(pct([r["latency"] for r in rows], 0.95), 2),
        "decode_tok_s_p50": round(statistics.median(r["decode_tok_s"] for r in rows), 1),
        "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in rows)),
        "completion_tokens_mean": round(statistics.mean(r["completion_tokens"] for r in rows)),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        **{m: round(statistics.mean(s[m] for s in scores), 4) for m in OPEN_METRICS},
    }
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if not args.limit:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    from mrl.power import keep_awake

    with keep_awake():
        main()
