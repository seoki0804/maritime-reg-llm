"""Retrieve articles for every exam question with every retriever, from the corpus in force on
the question's exam day. The query is the question with its four choices. Writes the top chunk
ids per retriever to ``data/exams/ctx_<set>.jsonl`` for mrl.exams.evaluate.

    python -m mrl.exams.retrieve +set=dev
    python -m mrl.exams.retrieve +set=test '+dense=[bge-m3]' +rerank=false
"""

import gc
import json
from collections import defaultdict
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from mrl.retrieval.fuse import rrf
from mrl.retrieval.search import BM25, Dense, Reranker, collection_name, read_chunks

KEEP = 10  # chunks kept per retriever
DEPTH = 50  # chunks per retriever before fusion


def query_text(item: dict) -> str:
    return item["question"] + "\n" + "\n".join(item["choices"])


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    import torch
    from qdrant_client import QdrantClient

    root = Path(hydra.utils.get_original_cwd())
    rc = cfg.retrieval
    index_dir = root / rc.index_dir
    name = cfg.get("set", "dev")
    with (root / "data" / "exams" / f"law_{name}.jsonl").open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f]
    by_date: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_date[it["date"]].append(it)
    chunks = {d: read_chunks(index_dir, d) for d in by_date}
    text_of = {d: {c["id"]: c["text"] for c in cs} for d, cs in chunks.items()}
    runs: dict[str, dict[str, list[str]]] = defaultdict(dict)  # item id -> retriever -> ids

    for date, group in by_date.items():
        bm25 = BM25(chunks[date], **rc.bm25)
        for it, hits in zip(group, bm25.search([query_text(i) for i in group], k=DEPTH),
                            strict=True):  # fmt: skip
            runs[it["id"]]["bm25"] = [c for c, _ in hits]

    # +dense=[bge-m3] keeps those dense models only, +rerank=false skips the reranker
    dense = {k: v for k, v in rc.dense.items() if k in cfg.get("dense", list(rc.dense))}
    rerank = cfg.get("rerank", True)
    client = QdrantClient(path=str(index_dir / "qdrant"))
    for key, spec in dense.items():
        spec = {"batch_size": rc.batch_size, **OmegaConf.to_container(spec)}
        enc = Dense(key, **spec, max_seq_length=rc.max_seq_length)
        for date, group in by_date.items():
            hits = enc.search(client, collection_name(key, date), [query_text(i) for i in group],
                              k=DEPTH)  # fmt: skip
            for it, h in zip(group, hits, strict=True):
                runs[it["id"]][key] = [c for c, _ in h]
        del enc
        gc.collect()
        torch.cuda.empty_cache()
    client.close()

    reranker = Reranker(rc.reranker, max_length=rc.max_seq_length) if rerank else None
    for it in items:
        r = runs[it["id"]]
        for key in dense:
            fused = [c for c, _ in rrf([r["bm25"], r[key]], k=rc.rrf_k, top=DEPTH)]
            r[f"bm25+{key}"] = fused
            if reranker:
                cands = [(c, text_of[it["date"]][c]) for c in fused[: rc.rerank_depth]]
                r[f"bm25+{key}+rerank"] = [c for c, _ in reranker.rerank(query_text(it), cands)]

    out = root / "data" / "exams" / f"ctx_{name}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            row = {"id": it["id"], "date": it["date"]}
            row["runs"] = {k: v[:KEEP] for k, v in runs[it["id"]].items()}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote", out, "retrievers:", sorted(runs[items[0]["id"]]))


if __name__ == "__main__":
    main()
