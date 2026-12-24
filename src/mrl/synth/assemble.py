"""Turn teacher replies into question sets: rule checks, the teacher's review, duplicate removal
and a split by article.

Splits (by a hash of the article ref, so they stay put when the data is regenerated):
- ``test_unseen``: questions on 10% of articles that never appear in training
- ``dev``: questions on another 5% of articles
- ``test_seen``: one held-out question from every tenth training article
- ``train``: the rest

    python -m mrl.synth.assemble --chunks data/index/chunks_2025-12-31.jsonl \
        --raw data/synth/raw.jsonl --review data/synth/reviewed.jsonl --out data/qa
    python -m mrl.synth.assemble --fresh \
        --chunks data/corpus/changed_2025-12-31_2026-12-23.jsonl --raw data/synth/fresh_raw.jsonl \
        --out data/qa
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from mrl.retrieval.chunks import clean, header
from mrl.synth.filters import check, check_fresh, dedupe_key, parse_items


def bucket(ref: str, salt: str = "split") -> int:
    return int(hashlib.md5(f"{salt}:{ref}".encode()).hexdigest(), 16) % 100


def split_of(ref: str) -> str:
    b = bucket(ref)
    return "test_unseen" if b < 10 else "dev" if b < 15 else "train"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def review_verdicts(rows: list[dict]) -> dict[str, bool]:
    out = {}
    for row in rows:
        reply = row["reply"]
        start, end = reply.find("{"), reply.rfind("}")
        try:
            out[row["key"]] = bool(json.loads(reply[start : end + 1]).get("ok"))
        except (json.JSONDecodeError, AttributeError):
            out[row["key"]] = False
    return out


def assemble(chunks: dict, raw: list[dict], verdicts: dict[str, bool] | None):
    drops: Counter = Counter()
    seen_q: set[str] = set()
    by_article: dict[str, list[dict]] = defaultdict(list)
    for row in raw:
        chunk = chunks[row["key"]]
        items = parse_items(row["reply"])
        if items is None:
            drops["unparsable_reply"] += 1
            continue
        for i, item in enumerate(items):
            reason = check(item, chunk["text"])
            key = f"{row['key']}|{i}"
            if reason is None and verdicts is not None and not verdicts.get(key, False):
                reason = "teacher_review"
            if reason is None:
                dk = dedupe_key(item["question"])
                reason = "duplicate" if dk in seen_q else None
                seen_q.add(dk)
            if reason:
                drops[reason] += 1
                continue
            by_article[chunk["article_id"]].append(
                {
                    "id": key,
                    "type": item["type"],
                    "question": item["question"].strip(),
                    "choices": item.get("choices") if item["type"] == "mcq" else None,
                    "answer_index": item.get("answer_index") if item["type"] == "mcq" else None,
                    "answer": item["answer"].strip(),
                    "evidence": item["evidence"].strip(),
                    "gold": [chunk["ref"]],
                    "article_id": chunk["article_id"],
                    "domain": chunk["domain"],
                }
            )
    splits: dict[str, list[dict]] = defaultdict(list)
    for items in by_article.values():
        ref = items[0]["gold"][0]
        name = split_of(ref)
        if name == "train" and bucket(ref, salt="seen") < 10 and len(items) > 1:
            splits["test_seen"].append(items[0])
            items = items[1:]
        splits[name].extend(items)
    return splits, drops


def assemble_fresh(changed: dict, raw: list[dict]) -> tuple[list[dict], Counter]:
    """Freshness questions: answerable from the new text of a changed article only."""
    drops: Counter = Counter()
    out = []
    for row in raw:
        art = changed[row["key"]]
        new_text = f"{header(art)}\n{clean(art['text'])}"
        old_text = clean(art["old_text"]) if art.get("old_text") else None
        items = parse_items(row["reply"])
        if items is None:
            drops["unparsable_reply"] += 1
            continue
        for i, item in enumerate(items):
            reason = check_fresh(item, new_text, old_text)
            if reason:
                drops[reason] += 1
                continue
            out.append(
                {
                    "id": f"{row['key']}|{i}",
                    "type": item["type"],
                    "question": item["question"].strip(),
                    "answer": item["answer"].strip(),
                    "old_answer": item.get("old_answer"),
                    "evidence": item["evidence"].strip(),
                    "gold": [art["ref"]],
                    "article_id": art["id"],
                    "domain": art["domain"],
                    "effective": art["effective"],
                    "new_article": old_text is None,
                }
            )
    return out, drops


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--review", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stats", type=Path, default=Path("reports/synth/stats.json"))
    ap.add_argument("--fresh", action="store_true", help="--chunks is the changed-articles file")
    args = ap.parse_args()

    if args.fresh:
        changed = {r["id"]: r for r in _read_jsonl(args.chunks)}
        raw = _read_jsonl(args.raw)
        items, drops = assemble_fresh(changed, raw)
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / "fresh.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        stats = {"articles_asked": len(raw), "kept": len(items), "dropped": dict(drops)}
        path = args.stats.with_name("fresh_stats.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", "utf-8")
        print(json.dumps(stats, ensure_ascii=False, indent=1))
        return

    chunks = {c["id"]: c for c in _read_jsonl(args.chunks)}
    raw = _read_jsonl(args.raw)
    verdicts = review_verdicts(_read_jsonl(args.review)) if args.review else None
    splits, drops = assemble(chunks, raw, verdicts)

    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in splits.items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    stats = {
        "chunks_asked": len(raw),
        "kept": {k: len(v) for k, v in sorted(splits.items())},
        "dropped": dict(drops.most_common()),
        "by_type": dict(Counter(it["type"] for v in splits.values() for it in v)),
        "by_domain": dict(Counter(it["domain"] for v in splits.values() for it in v)),
    }
    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", "utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
