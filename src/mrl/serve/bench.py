"""Serving speed of the vLLM OpenAI-compatible server (M7).

Sends the synthetic dev short and scenario questions with their top 5 retrieved chunks, as in
mrl.train.evaluate, greedy, at most 256 new tokens, and measures per request the time to the
first token, the decode speed and the latency, and per run the request and token throughput.
The outputs are scored like mrl.train.evaluate, so the served model can be checked against
the Transformers evaluation.

``--models`` picks the served model of each request:
  base      the base model, no LoRA
  unified   the unified RAFT LoRA on every request
  experts   the domain LoRA of each request's vote route (mrl.router.labels.vote)
  <name>    any other served model name, e.g. the merged model

    python -m mrl.serve.bench --models unified --concurrency 1,4,8 --label bnb-multi-lora
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from mrl.router.labels import vote
from mrl.train.format import user_text

BASE = "kanana"


def stream_chat(url: str, model: str, messages: list[dict], max_tokens: int) -> dict:
    """One streamed chat completion: output text, token counts and timings in seconds."""
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first, parts, usage = None, [], {}
    with requests.post(f"{url}/chat/completions", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                text = choice.get("delta", {}).get("content")
                if text:
                    first = first or time.perf_counter()
                    parts.append(text)
    end = time.perf_counter()
    n_out = usage.get("completion_tokens", 0)
    return {
        "output": "".join(parts),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": n_out,
        "ttft": (first or end) - start,
        "latency": end - start,
        "decode_tok_s": (n_out - 1) / (end - first) if first and n_out > 1 and end > first else 0.0,
    }


def pct(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--models", default="unified")
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--label", required=True, help="server setup, e.g. bnb-multi-lora")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--date", default="2025-12-31")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=Path("reports/serve/bench.jsonl"))
    args = ap.parse_args()

    from kiwipiepy import Kiwi

    from mrl.retrieval.search import KEEP_TAGS
    from mrl.train.evaluate import OPEN_METRICS, score_open

    kiwi = Kiwi()

    def tokenize(text: str) -> list[str]:
        return [t.form for t in kiwi.tokenize(text) if t.tag.split("-")[0] in KEEP_TAGS]

    with Path(f"data/index/chunks_{args.date}.jsonl").open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    text_of = {c["id"]: c["text"] for c in chunks}
    domain_of = {c["id"]: c["domain"] for c in chunks}
    article = defaultdict(str)
    for c in chunks:
        article[c["ref"]] += c["text"] + "\n"
    with Path(f"data/sft/{args.set}.jsonl").open(encoding="utf-8") as f:
        items = [it for it in map(json.loads, f) if it["type"] != "mcq"][: args.limit]

    def model_of(it: dict) -> str:
        if args.models == "base":
            return BASE
        if args.models == "experts":
            return vote(it["retrieved"], domain_of)
        return args.models

    def request(it: dict) -> dict:
        articles = [text_of[c] for c in it["retrieved"][:5]]
        messages = [{"role": "user", "content": user_text(it, articles)}]
        try:
            r = stream_chat(args.url, model_of(it), messages, args.max_tokens)
        except requests.RequestException as e:  # counted, scored as an empty answer
            r = {"output": "", "error": str(e)[:200], "prompt_tokens": 0, "completion_tokens": 0,
                 "ttft": 0.0, "latency": 0.0, "decode_tok_s": 0.0}  # fmt: skip
        return {"id": it["id"], "model": model_of(it), **r}

    for it in items[:2]:  # warm-up, not measured
        request(it)
    for c in map(int, args.concurrency.split(",")):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=c) as pool:
            rows = list(pool.map(request, items))
        wall = time.perf_counter() - start
        ok = [r for r in rows if "error" not in r]
        scores = [score_open(it, r["output"], article[it["gold"][0]], tokenize)
                  for it, r in zip(items, rows, strict=True)]  # fmt: skip
        row = {
            "label": args.label,
            "models": args.models,
            "concurrency": c,
            "n": len(rows),
            "errors": len(rows) - len(ok),
            "wall_s": round(wall, 1),
            "req_per_s": round(len(rows) / wall, 3),
            "out_tok_per_s": round(sum(r["completion_tokens"] for r in rows) / wall, 1),
            "ttft_p50": round(statistics.median(r["ttft"] for r in ok), 3),
            "ttft_p95": round(pct([r["ttft"] for r in ok], 0.95), 3),
            "latency_p50": round(statistics.median(r["latency"] for r in ok), 2),
            "latency_p95": round(pct([r["latency"] for r in ok], 0.95), 2),
            "decode_tok_s_p50": round(statistics.median(r["decode_tok_s"] for r in ok), 1),
            "prompt_tokens_mean": round(statistics.mean(r["prompt_tokens"] for r in ok)),
            "completion_tokens_mean": round(statistics.mean(r["completion_tokens"] for r in ok)),
            **{m: round(statistics.mean(s[m] for s in scores), 4) for m in OPEN_METRICS},
        }
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if args.limit:
            continue
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        preds = Path("data/serve") / f"{args.label}__{args.models}__c{c}.jsonl"
        preds.parent.mkdir(parents=True, exist_ok=True)
        with preds.open("w", encoding="utf-8") as f:
            for r, s in zip(rows, scores, strict=True):
                f.write(json.dumps({**r, **s}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
