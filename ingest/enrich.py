"""Offline: add plain-English search keywords to every award chunk (contextual enrichment).

Award wording often differs from how workers ask. Clause 29.2 says "Monday to Friday,
7.00 pm to midnight" but never "evening", so neither dense nor BM25 search finds it for
"when does evening pay start". This script asks the LLM ONCE per chunk for the words a
worker would type, and saves them to a JSON file. embed.py then embeds "keywords + text".

The keywords are only used to FIND a clause. The text stored in Qdrant and shown to the
LLM stays the original award wording.

    python -m ingest.enrich MA000009             # only chunks not done yet (safe to re-run)
    python -m ingest.enrich MA000009 --limit 5   # try a few first
    python -m ingest.enrich MA000009 --force     # redo everything
    python -m ingest.enrich MA000009 --delay 0   # no pause between calls (paid tier)

Keys are a hash of the chunk text, so when the award changes only new or edited chunks
are sent to the LLM again. Commit the output file: it is reviewed data, not a cache.
"""
import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

from pydantic import BaseModel, Field

from app import config

log = logging.getLogger(__name__)
MAX_KEYWORDS = 10
MAX_KEYWORD_LEN = 50
SAVE_EVERY = 20

PROMPT = (
    "You help a search engine find clauses of an Australian modern award.\n"
    "Read the clause and list 3 to 10 short words or phrases that a hospitality worker "
    "would type when looking for it, in plain everyday English (for example 'evening rate', "
    "'night shift', 'weekend pay', 'unpaid break', 'getting fired').\n"
    "Rules: only describe what the clause covers. Use fewer phrases for short clauses. "
    "No near duplicates. No numbers, dollar amounts, percentages or times. No advice. "
    "Do not repeat the clause number."
)


class Keywords(BaseModel):
    keywords: list[str] = Field(description="3 to 10 plain-English search phrases")


def chunk_key(text: str) -> str:
    """Stable id for a chunk: changes only when its text changes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def keywords_path(award: str) -> Path:
    return config.PROCESSED_DIR / f"{award}_keywords.json"


def load_keywords(award: str) -> dict[str, dict]:
    path = keywords_path(award)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_keywords(award: str, data: dict[str, dict]) -> None:
    """Write to a temp file then rename, so a crash never leaves a half-written file."""
    path = keywords_path(award)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def clean(words: list[str]) -> list[str]:
    """Lowercase, trim, drop empty, overly long or duplicate phrases, cap the count."""
    out = []
    for w in words:
        w = " ".join(str(w).lower().split()).strip(" .,;")
        if w and len(w) <= MAX_KEYWORD_LEN and w not in out:
            out.append(w)
    return out[:MAX_KEYWORDS]


def ask_llm(llm, text: str, retries: int = 4) -> list[str]:
    """One LLM call with backoff, because free tiers rate-limit."""
    from langchain_core.messages import HumanMessage, SystemMessage
    for attempt in range(retries):
        try:
            res = llm.invoke([SystemMessage(PROMPT), HumanMessage(text[:4000])])
            return clean(res.keywords)
        except Exception as e:  # rate limits and timeouts: wait and retry
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt * 5
            log.warning("LLM call failed (%s), retrying in %ds", type(e).__name__, wait)
            time.sleep(wait)
    return []


def get_enrich_llm():
    """Batch jobs use their own model (ENRICH_MODEL) so they don't eat the app's daily quota."""
    from langchain_groq import ChatGroq
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to .env (see .env.example).")
    return ChatGroq(model=config.ENRICH_MODEL, api_key=config.GROQ_API_KEY, temperature=0)


def enrich(award: str, llm=None, limit: int | None = None, force: bool = False,
           delay: float = 0.0) -> int:
    """Fill in keywords for chunks that do not have them. Returns how many were added."""
    chunks = json.loads((config.PROCESSED_DIR / f"{award}_chunks.json").read_text(encoding="utf-8"))
    data = {} if force else load_keywords(award)
    todo = [c for c in chunks if chunk_key(c["text"]) not in data]
    if limit:
        todo = todo[:limit]
    log.info("%d chunks, %d already done, %d to enrich", len(chunks), len(chunks) - len(todo), len(todo))
    if not todo:
        return 0

    if llm is None:
        llm = get_enrich_llm().with_structured_output(Keywords)

    try:
        for i, c in enumerate(todo, 1):
            data[chunk_key(c["text"])] = {"clause": c["clause"], "keywords": ask_llm(llm, c["text"])}
            if delay:
                time.sleep(delay)                 # stay under the free tier's requests per minute
            if i % SAVE_EVERY == 0:
                save_keywords(award, data)
                log.info("enriched %d/%d", i, len(todo))
    finally:
        save_keywords(award, data)                # keep every finished chunk, even on a crash or Ctrl+C
    # drop keywords for chunks that no longer exist (award was updated)
    live = {chunk_key(c["text"]) for c in chunks}
    data = {k: v for k, v in data.items() if k in live}
    save_keywords(award, data)
    return len(todo)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description="Add search keywords to award chunks")
    p.add_argument("award", help="award code, e.g. MA000009")
    p.add_argument("--limit", type=int, default=None, help="only this many chunks (for a trial)")
    p.add_argument("--force", action="store_true", help="redo every chunk")
    p.add_argument("--delay", type=float, default=2.0, help="seconds between LLM calls")
    a = p.parse_args()
    n = enrich(a.award, limit=a.limit, force=a.force, delay=a.delay)
    print(f"enriched {n} chunks -> {keywords_path(a.award)}")


if __name__ == "__main__":
    main()