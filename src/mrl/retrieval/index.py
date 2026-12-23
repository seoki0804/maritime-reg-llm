"""Build the retrieval indexes for each corpus date.

Writes ``data/index/chunks_<date>.jsonl`` and one Qdrant collection per dense model and date in
``data/index/qdrant`` (local mode, no server). BM25 is rebuilt in memory when searching, so only
its build time is recorded. Timing and GPU memory go to ``reports/retrieval/index_stats.json``.

    python -m mrl.retrieval.index
    python -m mrl.retrieval.index retrieval.dense='{bge-m3: {model: BAAI/bge-m3}}'
"""

import gc
import json
import time
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from mrl.retrieval.chunks import make_chunks
from mrl.retrieval.search import BM25, Dense, collection_name


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    import torch
    from qdrant_client import QdrantClient

    root = Path(hydra.utils.get_original_cwd())
    rc = cfg.retrieval
    index_dir = root / rc.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)
    stats_path = root / cfg.paths.reports / "retrieval" / "index_stats.json"
    stats = json.loads(stats_path.read_text("utf-8")) if stats_path.exists() else {}

    chunks_by_date = {}
    for date in cfg.corpus.dates:
        rows = _read_jsonl(root / cfg.paths.corpus / f"articles_{date}.jsonl")
        chunks = make_chunks(rows, max_chars=rc.max_chars)
        chunks_by_date[date] = chunks
        with (index_dir / f"chunks_{date}.jsonl").open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        t = time.perf_counter()
        BM25(chunks, **rc.bm25)
        stats.setdefault(date, {})["chunks"] = {
            "articles": len(rows),
            "chunks": len(chunks),
            "split_articles": len({c["article_id"] for c in chunks if "#" in c["id"]}),
        }
        stats[date]["bm25"] = {"build_sec": round(time.perf_counter() - t, 1)}
        print(date, stats[date]["chunks"], stats[date]["bm25"])

    client = QdrantClient(path=str(index_dir / "qdrant"))
    for key, spec in rc.dense.items():
        todo = {
            date: chunks
            for date, chunks in chunks_by_date.items()
            if rc.rebuild
            or not client.collection_exists(collection_name(key, date))
            or client.count(collection_name(key, date)).count != len(chunks)
        }
        if not todo:
            print(key, "up to date")
            continue
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        spec = {"batch_size": rc.batch_size, **OmegaConf.to_container(spec)}
        enc = Dense(key, **spec, max_seq_length=rc.max_seq_length)
        load_sec = time.perf_counter() - t
        for date, chunks in todo.items():
            torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            dim = enc.build(client, collection_name(key, date), chunks)
            stats[date][key] = {
                "model": spec["model"],
                "batch_size": spec["batch_size"],
                "dim": dim,
                "load_sec": round(load_sec, 1),
                "encode_sec": round(time.perf_counter() - t, 1),
                "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            print(date, key, stats[date][key])
        del enc
        gc.collect()
        torch.cuda.empty_cache()
    client.close()

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main()
