"""Runtime retrieval: dense / BM25 / hybrid (RRF) search over Qdrant, with optional reranking.

Dense vectors come from bge-m3, either through an API (EMBED_BACKEND=api, the default,
used in prod) or a local model (EMBED_BACKEND=local, offline fallback, same model).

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
    is_schedule: bool = False          # appendix (Schedule A, B ...) rather than a main clause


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


@lru_cache
def get_embed_client():
    if not config.EMBED_API_KEY:
        raise RuntimeError("EMBED_API_KEY is not set (or use EMBED_BACKEND=local)")
    from openai import OpenAI
    return OpenAI(base_url=config.EMBED_API_BASE, api_key=config.EMBED_API_KEY,
                  timeout=15, max_retries=3)


# ---------- encoding (also used by ingest/embed.py, so both sides always match) ----------
def _normalize(v: list[float]) -> list[float]:
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v] if n else v


def encode_dense(texts: list[str], batch: int = 64) -> list[list[float]]:
    if config.EMBED_BACKEND == "local":
        return get_dense().encode(texts, batch_size=16, normalize_embeddings=True,
                                  show_progress_bar=len(texts) > 1).tolist()
    if config.EMBED_BACKEND != "api":
        raise ValueError(f"unknown EMBED_BACKEND: {config.EMBED_BACKEND}")
    out: list[list[float]] = []
    for i in range(0, len(texts), batch):
        resp = get_embed_client().embeddings.create(
            model=config.EMBED_API_MODEL, input=texts[i:i + batch])
        out.extend(_normalize(d.embedding) for d in sorted(resp.data, key=lambda d: d.index))
    if len(out) != len(texts):
        raise RuntimeError(f"embedding API returned {len(out)} vectors for {len(texts)} texts")
    return out


@lru_cache(maxsize=1024)
def encode_query(query: str) -> tuple[float, ...]:
    """Cached: the same question asked twice costs one API call."""
    return tuple(encode_dense([query])[0])


def encode_sparse(texts: list[str], query: bool = False) -> list[models.SparseVector]:
    model = get_sparse()
    embs = model.query_embed(texts) if query else model.embed(texts)
    return [models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist()) for e in embs]


def award_filter(award: str | None, schedules: bool = True) -> models.Filter | None:
    """Filter by award; schedules=False drops the appendices (rate tables etc.)."""
    must = [models.FieldCondition(key="award", match=models.MatchValue(value=award))] if award else []
    must_not = [] if schedules else [
        models.FieldCondition(key="is_schedule", match=models.MatchValue(value=True))]
    return models.Filter(must=must, must_not=must_not) if (must or must_not) else None


# ---------- search ----------
def search(query: str, k: int = config.TOP_K, award: str | None = None,
           mode: Mode = config.SEARCH_MODE, rerank: bool = config.RERANK,
           fetch: int = config.FETCH_K, schedules: bool = config.SEARCH_SCHEDULES) -> list[Hit]:
    client, flt = get_client(), award_filter(award, schedules)
    n = fetch if rerank else k

    if mode == "dense":
        res = client.query_points(config.COLLECTION, query=list(encode_query(query)), using="dense",
                                  query_filter=flt, limit=n, with_payload=True)
    elif mode == "sparse":
        res = client.query_points(config.COLLECTION, query=encode_sparse([query], query=True)[0],
                                  using="sparse", query_filter=flt, limit=n, with_payload=True)
    elif mode == "hybrid":
        res = client.query_points(
            config.COLLECTION,
            prefetch=[
                models.Prefetch(query=list(encode_query(query)), using="dense", filter=flt, limit=fetch),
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
    p.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default=config.SEARCH_MODE)
    p.add_argument("--rerank", action="store_true", default=config.RERANK)
    p.add_argument("--schedules", action="store_true", default=config.SEARCH_SCHEDULES,
                   help="also search the Schedules (appendices)")
    a = p.parse_args()
    for h in search(a.query, award=a.award, mode=a.mode, rerank=a.rerank, schedules=a.schedules):
        print(f"{h.score:>7}  clause {h.clause:<8} {h.title}")
    get_client().close()


if __name__ == "__main__":
    main()