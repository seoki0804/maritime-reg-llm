"""Rank fusion and article-level scoring. No model dependencies, so CI can test it."""

from collections.abc import Iterable, Sequence


def to_articles(chunk_hits: Iterable[tuple[str, float]], article_of: dict[str, str]) -> list:
    """Collapse ranked chunk hits into ranked articles: an article takes its best chunk."""
    seen: dict[str, float] = {}
    for chunk_id, score in chunk_hits:
        article = article_of[chunk_id]
        if article not in seen:
            seen[article] = score
    return list(seen.items())


def rrf(rankings: Sequence[Sequence[str]], k: int = 60, top: int | None = None) -> list:
    """Reciprocal rank fusion (Cormack et al., 2009): score = sum of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return fused[:top] if top else fused


def recall_at(ranked: Sequence[str], gold: set[str], k: int) -> float:
    """Share of the gold articles found in the top k."""
    if not gold:
        raise ValueError("a query needs at least one gold article")
    return len(gold.intersection(ranked[:k])) / len(gold)


def reciprocal_rank(ranked: Sequence[str], gold: set[str]) -> float:
    for rank, item in enumerate(ranked, start=1):
        if item in gold:
            return 1.0 / rank
    return 0.0


def score(runs: dict[str, Sequence[str]], golds: dict[str, set[str]], ks=(1, 5, 10)) -> dict:
    """Mean Recall@k and MRR over queries. runs maps a query id to its ranked article ids."""
    n = len(golds)
    out = {f"recall@{k}": sum(recall_at(runs[q], g, k) for q, g in golds.items()) / n for k in ks}
    out["mrr"] = sum(reciprocal_rank(runs[q], g) for q, g in golds.items()) / n
    out["queries"] = n
    return out
