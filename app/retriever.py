"""Runtime retrieval: hybrid search (dense + BM25, RRF) over Qdrant, with optional reranking.

    from app.retriever import search
    hits = search("when does overtime start", award="MA000009", rerank=True)

CLI:  python -m app.retriever "when does overtime start" [--mode dense|sparse|hybrid] [--rerank]
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from qdrant_client import QdrantClient, models

from app import config

log = logging.getLogger(__name__)
Mode = Literal["dense", "sparse", "hybrid"]


@dataclass
class Hit:
    award: str
    clause: str
    parent_clause: str
    title: str
    part: str
    text: str
    score: float
    first_score: float | None = None   # score before reranking


# ---------- shared resources, each loaded once ----------
@lru_cache
def get_client() -> QdrantClient:
    if config.QDRANT_URL:
        return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
    return QdrantClient(path=str(config.QDRANT_LOCAL_PATH))


@lru_cache
def get_dense():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.DENSE_MODEL)


@lru_cache
def get_sparse():
    from fastembed import SparseTextEmbedding
    return SparseTextEmbedding(config.SPARSE_MODEL)


@lru_cache
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, max_length=512)


# ---------- encoding (also used by ingest/embed.py, so both sides always match) ----------
def encode_dense(texts: list[str]) -> list[list[float]]:
    return get_dense().encode(texts, batch_size=16, normalize_embeddings=True,
                              show_progress_bar=len(texts) > 1).tolist()


def encode_sparse(texts: list[str], query: bool = False) -> list[models.SparseVector]:
    model = get_sparse()
    embs = model.query_embed(texts) if query else model.embed(texts)
    return [models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist()) for e in embs]


def award_filter(award: str | None) -> models.Filter | None:
    if not award:
        return None
    return models.Filter(must=[models.FieldCondition(key="award", match=models.MatchValue(value=award))])


# ---------- search ----------
def search(query: str, k: int = config.TOP_K, award: str | None = None,
           mode: Mode = config.SEARCH_MODE, rerank: bool = config.RERANK,
           fetch: int = config.FETCH_K) -> list[Hit]:
    client, flt = get_client(), award_filter(award)
    n = fetch if rerank else k

    if mode == "dense":
        res = client.query_points(config.COLLECTION, query=encode_dense([query])[0], using="dense",
                                  query_filter=flt, limit=n, with_payload=True)
    elif mode == "sparse":
        res = client.query_points(config.COLLECTION, query=encode_sparse([query], query=True)[0],
                                  using="sparse", query_filter=flt, limit=n, with_payload=True)
    elif mode == "hybrid":
        res = client.query_points(
            config.COLLECTION,
            prefetch=[
                models.Prefetch(query=encode_dense([query])[0], using="dense", filter=flt, limit=fetch),
                models.Prefetch(query=encode_sparse([query], query=True)[0], using="sparse",
                                filter=flt, limit=fetch),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=n, with_payload=True,
        )
    else:
        raise ValueError(f"unknown mode: {mode}")

    hits = [Hit(score=round(p.score, 3), **p.payload) for p in res.points]
    if rerank and hits:
        scores = get_reranker().predict([(query, h.text) for h in hits])
        for h, s in zip(hits, scores):
            h.first_score, h.score = h.score, round(float(s), 3)
        hits.sort(key=lambda h: h.score, reverse=True)

    log.debug("search %r mode=%s rerank=%s -> %s", query, mode, rerank, [h.clause for h in hits[:k]])
    return hits[:k]


def main() -> None:
    p = argparse.ArgumentParser(description="Search the award index")
    p.add_argument("query")
    p.add_argument("--award", default=None)
    p.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default="hybrid")
    p.add_argument("--rerank", action="store_true")
    a = p.parse_args()
    for h in search(a.query, award=a.award, mode=a.mode, rerank=a.rerank):
        print(f"{h.score:>7}  clause {h.clause:<8} {h.title}")
    get_client().close()


if __name__ == "__main__":
    main()