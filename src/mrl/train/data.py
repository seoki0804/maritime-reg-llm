"""Retrieved articles for the synthetic QA splits, RAFT-style (Zhang et al., 2024).

Every question gets the top chunks of the default retriever (BM25 + BGE-M3, RRF) from the
training snapshot, queried the way it is at inference: the question, plus the choices for
multiple-choice items. For training, a share ``raft_p`` of the questions sees its source chunk
among k chunks (put in at a random place when the retriever missed it); the rest see k
distractors only and keep the same answer, so the model also learns the law itself.

Writes ``data/sft/<split>.jsonl``: the item (choices shuffled), ``retrieved`` (the plain top
chunks, for evaluation) and ``context`` (the RAFT chunks, for training). Texts stay in the
chunk file.

    python -m mrl.train.data
"""

import json
import random
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from mrl.retrieval.fuse import rrf
from mrl.retrieval.search import BM25, Dense, collection_name, read_chunks
from mrl.train.format import shuffle_choices, source_chunk

KEEP = 10  # plain retrieved chunks kept per question


def query_text(item: dict) -> str:
    if item["type"] == "mcq":
        return item["question"] + "\n" + "\n".join(item["choices"])
    return item["question"]


def raft_context(
    item: dict, ranked: list[str], article_of: dict[str, str], k: int, p: float, seed: int
) -> tuple[list[str], bool]:
    """k chunk ids for one training question and whether its source chunk is among them.
    Distractors are the best-ranked chunks of other articles."""
    rng = random.Random(f"{seed}:raft:{item['id']}")
    gold = source_chunk(item)
    if gold not in article_of:  # an article not in this corpus (added later)
        return ranked[:k], False
    others = [c for c in ranked if article_of[c] != article_of[gold]]
    if rng.random() >= p:
        return others[:k], False
    top = ranked[:k]
    if gold in top:
        return top, True
    ctx = [c for c in top if article_of[c] != article_of[gold]][: k - 1]
    ctx.insert(rng.randrange(len(ctx) + 1), gold)
    return ctx, True


@hydra.main(config_path="../../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    from qdrant_client import QdrantClient

    root = Path(hydra.utils.get_original_cwd())
    rc, sc = cfg.retrieval, cfg.sft
    date = sc.date
    index_dir = root / rc.index_dir
    chunks = read_chunks(index_dir, date)
    article_of = {c["id"]: c["article_id"] for c in chunks}

    splits = {}
    for name in sc.splits:
        with (root / sc.qa_dir / f"{name}.jsonl").open(encoding="utf-8") as f:
            splits[name] = [shuffle_choices(json.loads(line), sc.seed) for line in f]
    items = [it for rows in splits.values() for it in rows]
    queries = [query_text(it) for it in items]

    fuse = list(rc.default.fuse)
    runs = []
    if "bm25" in fuse:
        runs.append([[c for c, _ in h] for h in BM25(chunks, **rc.bm25).search(queries, sc.depth)])
    client = QdrantClient(path=str(index_dir / "qdrant"))
    for key in (f for f in fuse if f != "bm25"):
        spec = {"batch_size": rc.batch_size, **OmegaConf.to_container(rc.dense[key])}
        enc = Dense(key, **spec, max_seq_length=rc.max_seq_length)
        hits = enc.search(client, collection_name(key, date), queries, k=sc.depth)
        runs.append([[c for c, _ in h] for h in hits])
    client.close()
    ranked = {
        it["id"]: [c for c, _ in rrf([r[i] for r in runs], k=rc.rrf_k, top=sc.depth)]
        for i, it in enumerate(items)
    }

    out_dir = root / sc.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, rows in splits.items():
        found = with_gold = 0
        with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for it in rows:
                r = ranked[it["id"]]
                ctx, has_gold = raft_context(it, r, article_of, sc.k, sc.raft_p, sc.seed)
                gold_article = article_of.get(source_chunk(it))
                found += gold_article in {article_of[c] for c in r[: sc.k]}
                with_gold += has_gold
                row = {**it, "retrieved": r[:KEEP], "context": ctx, "context_has_gold": has_gold}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats[name] = {
            "n": len(rows),
            f"gold_article_in_top{sc.k}": round(found / len(rows), 3),
            "context_has_gold": round(with_gold / len(rows), 3),
        }
    tag = "" if list(sc.splits) == ["train", "dev"] else "_" + "+".join(sc.splits) + f"_{date}"
    report = root / cfg.paths.reports / "sft" / f"data{tag}.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    summary = {"date": date, "retriever": fuse, **OmegaConf.to_container(sc, resolve=True)}
    summary["sets"] = stats
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
