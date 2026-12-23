"""Compare retrievers on a question set with gold articles.

The question file is JSON lines: ``{"id", "question", "gold": ["「선원법」 제60조", ...]}``; gold
articles are given as refs (law title and article number), which stay stable across corpus
versions. Ranks are scored at article level: a split article counts once, by its best chunk.

Systems: BM25, each dense model, BM25 + each dense model fused by RRF, and the reranker over the
top ``rerank_depth`` chunks of every fused run. Results go to ``reports/retrieval/<set>.json``.

    python -m mrl.retrieval.evaluate +retrieval.eval.queries=data/qa/dev.jsonl
"""

import json
import time
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from mrl.retrieval.fuse import rrf, score, to_articles
from mrl.retrieval.search import BM25, Dense, Reranker, collection_name, read_chunks

DEPTH = 50  # chunks kept per system before fusion


def load_queries(path: Path, ref_to_article: dict[str, str]) -> tuple[list[dict], list[str]]:
    """Queries whose gold refs are all in the corpus, and the refs that were not found."""
    queries, missing = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            gold = [ref_to_article.get(r) for r in q["gold"]]
            if None in gold:
                missing.extend(r for r in q["gold"] if r not in ref_to_article)
                continue
            queries.append({**q, "gold_ids": set(gold)})
    return queries, missing


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    import torch
    from qdrant_client import QdrantClient

    root = Path(hydra.utils.get_original_cwd())
    rc = cfg.retrieval
    date = rc.eval.get("date", cfg.corpus.asof)
    qpath = root / rc.eval.queries
    index_dir = root / rc.index_dir

    chunks = read_chunks(index_dir, date)
    article_of = {c["id"]: c["article_id"] for c in chunks}
    text_of = {c["id"]: c["text"] for c in chunks}
    ref_to_article = {c["ref"]: c["article_id"] for c in chunks}
    queries, missing = load_queries(qpath, ref_to_article)
    texts = [q["question"] for q in queries]
    golds = {q["id"]: q["gold_ids"] for q in queries}

    chunk_runs: dict[str, list[list[str]]] = {}  # system -> per-query ranked chunk ids
    timing: dict[str, float] = {}

    t = time.perf_counter()
    bm25 = BM25(chunks, **rc.bm25)
    chunk_runs["bm25"] = [[c for c, _ in hits] for hits in bm25.search(texts, k=DEPTH)]
    timing["bm25"] = time.perf_counter() - t

    client = QdrantClient(path=str(index_dir / "qdrant"))
    for key, spec in rc.dense.items():
        t = time.perf_counter()
        enc = Dense(key, **OmegaConf.to_container(spec), max_seq_length=rc.max_seq_length)
        hits = enc.search(client, collection_name(key, date), texts, k=DEPTH)
        chunk_runs[key] = [[c for c, _ in h] for h in hits]
        timing[key] = time.perf_counter() - t
        del enc
        torch.cuda.empty_cache()
    client.close()

    for key in rc.dense:
        fused = [
            [c for c, _ in rrf([b, d], k=rc.rrf_k, top=DEPTH)]
            for b, d in zip(chunk_runs["bm25"], chunk_runs[key], strict=True)
        ]
        chunk_runs[f"bm25+{key}"] = fused

    reranker = Reranker(rc.reranker, max_length=rc.max_seq_length)
    for key in rc.dense:
        name = f"bm25+{key}"
        t = time.perf_counter()
        reranked = []
        for q, run in zip(texts, chunk_runs[name], strict=True):
            cands = [(c, text_of[c]) for c in run[: rc.rerank_depth]]
            reranked.append([c for c, _ in reranker.rerank(q, cands)])
        chunk_runs[f"{name}+rerank"] = reranked
        timing[f"{name}+rerank"] = time.perf_counter() - t

    results = {}
    for name, runs in chunk_runs.items():
        article_runs = {
            q["id"]: [a for a, _ in to_articles(((c, 0.0) for c in run), article_of)]
            for q, run in zip(queries, runs, strict=True)
        }
        results[name] = score(article_runs, golds)
        if name in timing:
            results[name]["sec_per_query"] = round(timing[name] / max(len(queries), 1), 4)

    out = {
        "queries_file": str(rc.eval.queries),
        "date": date,
        "queries": len(queries),
        "skipped_missing_gold": len(missing),
        "results": results,
    }
    out_path = root / cfg.paths.reports / "retrieval" / f"{qpath.stem}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for name, r in results.items():
        print(
            f"{name:32s} R@1 {r['recall@1']:.3f} R@5 {r['recall@5']:.3f} "
            f"R@10 {r['recall@10']:.3f} MRR {r['mrr']:.3f}"
        )


if __name__ == "__main__":
    main()
