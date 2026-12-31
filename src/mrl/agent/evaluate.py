"""Run the agent (mrl.agent.graph) on synthetic dev questions and on out-of-scope exam questions.

In-scope: the short and scenario questions of the synthetic dev set, scored like
mrl.train.evaluate (answer, citation, quote). A question the agent declines or finds no grounds
for scores 0. The agent's first answer, before verification, is scored too: it is the plain
retrieve-and-answer pipeline. Out of scope: a seeded sample of oos_dev (mrl.router.data); the
share the agent declines.

    python -m mrl.agent.evaluate --adapter models/<run>/adapter --router vote
"""

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from mrl.router.labels import vote


class Retriever:
    """BM25 and BGE-M3 fused with RRF over one date's corpus, optionally within a domain.
    Retrievers of several dates can share one BGE-M3 model (``dense``) and one Qdrant client
    (``client``: a local Qdrant folder takes one client per process)."""

    def __init__(
        self,
        date: str,
        cfg: dict,
        k: int = 5,
        depth: int = 50,
        dense=None,
        client=None,
        device: str = "cuda",
    ):
        from qdrant_client import QdrantClient

        from mrl.retrieval.search import BM25, Dense, collection_name, read_chunks

        rc = cfg["retrieval"]
        index_dir = Path(rc["index_dir"])
        self.chunks = read_chunks(index_dir, date)
        self.domain_of = {c["id"]: c["domain"] for c in self.chunks}
        self.bm25 = BM25(self.chunks, **rc["bm25"])
        spec = {"batch_size": rc["batch_size"], **rc["dense"]["bge-m3"]}
        self.dense = dense or Dense(
            "bge-m3", **spec, max_seq_length=rc["max_seq_length"], device=device
        )
        self.client = client or QdrantClient(path=str(index_dir / "qdrant"))
        self.collection = collection_name("bge-m3", date)
        self.k, self.depth, self.rrf_k = k, depth, rc["rrf_k"]

    def search(self, question: str, domain: str | None = None) -> tuple[list[str], float]:
        """Top k chunk ids, and the top BGE-M3 cosine similarity (the vote router's score)."""
        from mrl.retrieval.fuse import rrf

        depth = self.depth * (5 if domain else 1)
        bm25 = [c for c, _ in self.bm25.search([question], k=depth)[0]]
        dense = self.dense.search(self.client, self.collection, [question], self.depth, domain)[0]
        if domain:
            bm25 = [c for c in bm25 if self.domain_of[c] == domain][: self.depth]
        fused = rrf([bm25, [c for c, _ in dense]], k=self.rrf_k, top=self.k)
        return [c for c, _ in fused], dense[0][1] if dense else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kakaocorp/kanana-1.5-2.1b-instruct-2505")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--router", choices=["vote"], default="vote")
    ap.add_argument(
        "--threshold", type=float, help="in-scope score; default from the router report"
    )
    ap.add_argument("--date", default="2025-12-31")
    ap.add_argument("--set", default="dev")
    ap.add_argument("--oos-sample", type=int, default=100)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path, default=Path("reports/agent/eval.jsonl"))
    args = ap.parse_args()

    import torch
    from kiwipiepy import Kiwi

    from mrl.agent.graph import build
    from mrl.exams.evaluate import load_model
    from mrl.retrieval.search import KEEP_TAGS
    from mrl.router.data import load_sets
    from mrl.train.evaluate import OPEN_METRICS, score_open
    from mrl.train.format import user_text

    cfg = yaml.safe_load(Path("conf/config.yaml").read_text(encoding="utf-8"))
    report = json.loads(Path(cfg["router"]["report"]).read_text(encoding="utf-8"))
    threshold = args.threshold
    if threshold is None:
        threshold = report["oos"][args.router]["in_scope_original"]["threshold"]

    kiwi = Kiwi()

    def tokenize(text: str) -> list[str]:
        return [t.form for t in kiwi.tokenize(text) if t.tag.split("-")[0] in KEEP_TAGS]

    retriever = Retriever(args.date, cfg)
    ref_of = {c["id"]: c["ref"] for c in retriever.chunks}
    text_of = {c["id"]: c["text"] for c in retriever.chunks}
    article = defaultdict(str)
    for c in retriever.chunks:
        article[c["ref"]] += c["text"] + "\n"
    article = dict(article)

    model, tok = load_model(args.model, True, args.adapter, double_quant=True)

    def route(question: str):
        chunks, score = retriever.search(question)
        return vote(chunks, retriever.domain_of), score

    def search(question: str, domain: str | None) -> list[str]:
        return retriever.search(question, domain)[0]

    def generate(question: str, articles: list[str]) -> str:
        messages = [
            {
                "role": "user",
                "content": user_text({"type": "short", "question": question}, articles),
            }
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
        with torch.no_grad():
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        return tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)

    graph = build(route, search, generate, ref_of, article, text_of, threshold)

    with Path(f"data/qa/{args.set}.jsonl").open(encoding="utf-8") as f:
        items = [it for it in map(json.loads, f) if it["type"] != "mcq"][: args.limit]
    oos = load_sets()["oos_dev" if args.set == "dev" else "oos_test"]
    oos = random.Random(0).sample(oos, min(args.oos_sample, len(oos)))[: args.limit]

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    rows = []
    for it in items:
        s = graph.invoke({"question": it["question"]})
        final = s["answer"] if s["status"] == "answered" else ""
        first = s.get("first_output", "")
        gold_text = article.get(it["gold"][0], "")
        rows.append(
            {
                "id": it["id"],
                "status": s["status"],
                "attempts": s.get("attempt", 0),
                "verdict": s.get("verdict"),
                "domain": s["domain"],
                "label": it["domain"],
                "output": s["answer"],
                "agent": score_open(it, final, gold_text, tokenize),
                "first": score_open(it, first, gold_text, tokenize),
            }
        )
    oos_rows = []
    for q in oos:
        s = graph.invoke({"question": q["text"]})
        oos_rows.append({"key": f"oos:{q['id']}", "status": s["status"], "in_scope": s["in_scope"]})

    def mean(values):
        values = list(values)
        return round(sum(values) / len(values), 4) if values else None

    answered = [r for r in rows if r["status"] == "answered"]
    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "router": args.router,
        "threshold": threshold,
        "date": args.date,
        "set": args.set,
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "attempts": dict(Counter(r["attempts"] for r in rows)),
        "first_answer": {m: mean(r["first"][m] for r in rows) for m in OPEN_METRICS},
        "agent": {m: mean(r["agent"][m] for r in rows) for m in OPEN_METRICS},
        "agent_answered": {m: mean(r["agent"][m] for r in answered) for m in OPEN_METRICS},
        "route_acc": mean(r["domain"] == r["label"] for r in rows),
        "oos": {"n": len(oos_rows), "status": dict(Counter(r["status"] for r in oos_rows))},
        "minutes": round((time.perf_counter() - start) / 60, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    if args.limit:
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
    preds = Path("data/agent") / f"{args.set}__{args.router}.jsonl"
    preds.parent.mkdir(parents=True, exist_ok=True)
    with preds.open("w", encoding="utf-8") as f:
        for r in rows + oos_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    from mrl.power import keep_awake

    with keep_awake():
        main()
