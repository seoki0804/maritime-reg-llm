"""Retrievers over the chunks of one corpus date: BM25 on Kiwi morphemes, dense search in a
local Qdrant store, and a cross-encoder reranker. Heavy imports stay inside the classes so that
the rest of the package imports without them."""

import json
from pathlib import Path

# Kiwi tags kept for BM25: nouns, numbers, foreign words, Chinese characters, roots, verb and
# adjective stems. Particles and endings are dropped.
KEEP_TAGS = ("NNG", "NNP", "NNB", "NR", "NP", "SN", "SL", "SH", "XR", "VV", "VA")


def read_chunks(index_dir: Path, date: str) -> list[dict]:
    with (index_dir / f"chunks_{date}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def collection_name(model_key: str, date: str) -> str:
    return f"{model_key}__{date}"


class BM25:
    name = "bm25"

    def __init__(self, chunks: list[dict], k1: float = 1.2, b: float = 0.75):
        import bm25s
        from kiwipiepy import Kiwi

        self.kiwi = Kiwi()
        self.ids = [c["id"] for c in chunks]
        self.model = bm25s.BM25(k1=k1, b=b)
        self.model.index(self.tokenize([c["text"] for c in chunks]), show_progress=False)

    def tokenize(self, texts: list[str]) -> list[list[str]]:
        out = []
        for tokens in self.kiwi.tokenize(texts):
            kept = [t.form for t in tokens if t.tag.split("-")[0] in KEEP_TAGS]
            out.append(kept or ["<empty>"])
        return out

    def search(self, queries: list[str], k: int = 50) -> list[list[tuple[str, float]]]:
        k = min(k, len(self.ids))
        docs, scores = self.model.retrieve(self.tokenize(queries), k=k, show_progress=False)
        return [
            [(self.ids[d], float(s)) for d, s in zip(row_d, row_s, strict=True)]
            for row_d, row_s in zip(docs, scores, strict=True)
        ]


class Dense:
    def __init__(
        self,
        key: str,
        model: str,
        query_prompt: str | None = None,
        max_seq_length: int = 1024,
        batch_size: int = 16,
        device: str = "cuda",
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self.name = key
        self.query_prompt = query_prompt
        self.batch_size = batch_size
        dtype = {"dtype": torch.float16 if device.startswith("cuda") else torch.float32}
        self.model = SentenceTransformer(model, device=device, model_kwargs=dtype)
        self.model.max_seq_length = max_seq_length

    def encode(self, texts: list[str], query: bool = False):
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            prompt=self.query_prompt if query else None,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def build(self, client, collection: str, chunks: list[dict]) -> int:
        from qdrant_client import models

        vectors = self.encode([c["text"] for c in chunks])
        if client.collection_exists(collection):
            client.delete_collection(collection)
        client.create_collection(
            collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        client.upload_points(
            collection,
            points=[
                models.PointStruct(
                    id=i,
                    vector=v.tolist(),
                    payload={k: c[k] for k in ("id", "article_id", "domain", "law", "kind")},
                )
                for i, (c, v) in enumerate(zip(chunks, vectors, strict=True))
            ],
        )
        return int(vectors.shape[1])

    def search(
        self, client, collection: str, queries: list[str], k: int = 50, domain: str | None = None
    ) -> list[list[tuple[str, float]]]:
        from qdrant_client import models

        flt = None
        if domain:
            flt = models.Filter(
                must=[models.FieldCondition(key="domain", match=models.MatchValue(value=domain))]
            )
        out = []
        for vec in self.encode(queries, query=True):
            hits = client.query_points(
                collection, query=vec.tolist(), limit=k, query_filter=flt, with_payload=["id"]
            ).points
            out.append([(h.payload["id"], float(h.score)) for h in hits])
        return out


class Reranker:
    name = "rerank"

    def __init__(self, model: str, max_length: int = 1024, batch_size: int = 16):
        import torch
        from sentence_transformers import CrossEncoder

        self.batch_size = batch_size
        self.model = CrossEncoder(
            model, max_length=max_length, device="cuda", model_kwargs={"dtype": torch.float16}
        )

    def rerank(self, query: str, candidates: list[tuple[str, str]]) -> list[tuple[str, float]]:
        """candidates: (chunk id, chunk text) pairs. Returns them sorted by cross-encoder score."""
        scores = self.model.predict(
            [(query, text) for _, text in candidates],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        ranked = sorted(
            zip((cid for cid, _ in candidates), scores, strict=True), key=lambda x: -x[1]
        )
        return [(cid, float(s)) for cid, s in ranked]
