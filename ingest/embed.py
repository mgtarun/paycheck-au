"""Offline: build the Qdrant index for one award from its chunks file.

    python -m ingest.embed MA000009
"""
import argparse
import json
import logging
import uuid

from qdrant_client import models

from app import config
from app.retriever import award_filter, encode_dense, encode_sparse, get_client
from ingest.enrich import chunk_key, load_keywords

log = logging.getLogger(__name__)
PAYLOAD_FIELDS = ("award", "clause", "parent_clause", "title", "part", "text")


def is_schedule(clause: str) -> bool:
    """Main clauses start with a digit (28.1); Schedules don't (B.3, Schedule J)."""
    return not clause[:1].isdigit()


def search_text(chunk: dict, keywords: dict[str, dict]) -> str:
    """What gets embedded: the chunk plus its search keywords (from ingest/enrich.py).
    Only used to FIND the clause; the stored payload text stays the original."""
    kw = keywords.get(chunk_key(chunk["text"]), {}).get("keywords")
    return f"Search keywords: {', '.join(kw)}\n{chunk['text']}" if kw else chunk["text"]


def ensure_collection(dim: int) -> None:
    client = get_client()
    if client.collection_exists(config.COLLECTION):
        return
    client.create_collection(
        config.COLLECTION,
        vectors_config={"dense": models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )


def build(award: str) -> int:
    path = config.PROCESSED_DIR / f"{award}_chunks.json"
    chunks = json.loads(path.read_text(encoding="utf-8"))
    bad = [i for i, c in enumerate(chunks) if not c.get("text") or not c.get("clause")]
    if bad:
        raise ValueError(f"{len(bad)} chunks missing text or clause, e.g. index {bad[0]}")

    keywords = load_keywords(award)
    texts = [search_text(c, keywords) for c in chunks]
    missing = sum(1 for c in chunks if chunk_key(c["text"]) not in keywords)
    if missing:
        log.warning("%d of %d chunks have no keywords; run: python -m ingest.enrich %s",
                    missing, len(chunks), award)
    dense, sparse = encode_dense(texts), encode_sparse(texts)

    ensure_collection(len(dense[0]))
    client = get_client()
    client.delete(config.COLLECTION, points_selector=models.FilterSelector(filter=award_filter(award)))
    client.upsert(config.COLLECTION, points=[
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{award}-{c['clause']}-{i}")),
            vector={"dense": d, "sparse": s},
            payload={**{f: str(c.get(f) or "") for f in PAYLOAD_FIELDS},
                     "is_schedule": is_schedule(c["clause"])},
        )
        for i, (c, d, s) in enumerate(zip(chunks, dense, sparse))
    ])
    log.info("stored %d chunks for %s", len(chunks), award)
    return len(chunks)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description="Build the Qdrant index for an award")
    p.add_argument("award", help="award code, e.g. MA000009")
    n = build(p.parse_args().award)
    print(f"stored {n} chunks")
    get_client().close()


if __name__ == "__main__":
    main()