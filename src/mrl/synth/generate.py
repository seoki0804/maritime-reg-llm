"""Ask a teacher model behind an OpenAI-compatible server (llama.cpp ``llama-server`` or vLLM)
for questions on every chunk, then for a review of every item that passes the rule checks.

Runs where the server runs (a Kaggle GPU notebook), with only ``requests`` needed. Replies are
appended to JSON lines as they arrive, so an interrupted run resumes where it stopped.

    python -m mrl.synth.generate --chunks chunks_2025-12-31.jsonl --out raw.jsonl \
        --url http://127.0.0.1:8080/v1 --workers 8
    python -m mrl.synth.generate --stage review --chunks ... --raw raw.jsonl --out reviewed.jsonl
    python -m mrl.synth.generate --stage fresh --chunks changed_2025-12-31_2026-12-23.jsonl \
        --out fresh_raw.jsonl
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from mrl.retrieval.chunks import clean, header
from mrl.synth.filters import check, parse_items
from mrl.synth.prompts import (
    changed_lines,
    fresh_messages,
    question_messages,
    review_messages,
)


def chat(
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    retries: int = 3,
    temperature: float = 0.7,
) -> str:
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.8,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        # Qwen3.x hybrid-thinking models: answer directly
        "chat_template_kwargs": {"enable_thinking": False},
    }
    for attempt in range(retries):
        try:
            r = requests.post(f"{url}/chat/completions", json=body, timeout=600)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except (requests.RequestException, KeyError, ValueError):
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _run(
    jobs: dict[str, list[dict]],
    fn,
    out: Path,
    workers: int,
    max_tokens: int,
    args,
    temperature: float = 0.7,
) -> None:
    done = {r["key"] for r in _read_jsonl(out)}
    todo = {k: m for k, m in jobs.items() if k not in done}
    print(f"{len(done)} done, {len(todo)} to go")
    start = time.perf_counter()
    written = 0
    with out.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        futures = {
            pool.submit(chat, args.url, args.model, m, max_tokens, 3, temperature): k
            for k, m in todo.items()
        }
        for i, fut in enumerate(as_completed(futures), start=1):
            key = futures[fut]
            try:
                row = fn(key, fut.result())
            except Exception as e:  # keep going; failed keys are retried on the next run
                print("failed", key, type(e).__name__, e)
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            written += 1
            if i % 50 == 0:
                rate = i / (time.perf_counter() - start)
                print(f"{i}/{len(todo)} ({rate:.2f}/s)", flush=True)
    elapsed = time.perf_counter() - start
    print(
        f"wrote {written} of {len(todo)} in {elapsed:.0f}s ({written / max(elapsed, 1e-9):.2f}/s)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["questions", "review", "fresh"], default="questions")
    ap.add_argument("--chunks", type=Path, required=True, help="chunks, or changed articles")
    ap.add_argument("--raw", type=Path, help="questions output, for --stage review")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="teacher")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="first N chunks only (smoke test)")
    args = ap.parse_args()

    if args.stage == "fresh":
        jobs, cosmetic = {}, 0
        for row in _read_jsonl(args.chunks):
            old = clean(row["old_text"]) if row.get("old_text") else None
            changed = changed_lines(clean(row["text"]), old)
            if not changed:  # only amendment notes or spacing changed
                cosmetic += 1
                continue
            new = {"text": f"{header(row)}\n{clean(row['text'])}", "ref": row["ref"]}
            jobs[row["id"]] = fresh_messages(new, old or "(없음: 새로 생긴 조문)", changed)
        jobs = dict(list(jobs.items())[: args.limit])
        print(f"skipped {cosmetic} articles with no changed line")
        _run(jobs, lambda k, reply: {"key": k, "reply": reply}, args.out, args.workers, 1024, args)
        return

    chunks = {c["id"]: c for c in _read_jsonl(args.chunks)}
    if args.limit:
        chunks = dict(list(chunks.items())[: args.limit])

    if args.stage == "questions":
        jobs = {cid: question_messages(c) for cid, c in chunks.items()}
        _run(jobs, lambda k, reply: {"key": k, "reply": reply}, args.out, args.workers, 2048, args)
        return

    jobs = {}
    for row in _read_jsonl(args.raw):
        chunk = chunks.get(row["key"])
        for i, item in enumerate(parse_items(row["reply"]) or []):
            if chunk and check(item, chunk["text"]) is None:
                jobs[f"{row['key']}|{i}"] = review_messages(chunk, item)
    _run(jobs, lambda k, reply: {"key": k, "reply": reply}, args.out, args.workers, 256, args)


if __name__ == "__main__":
    main()
