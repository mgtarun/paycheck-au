"""Settings for the whole app. Change values here or in .env, never in other files."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# retrieval
DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-m3")      # local model (EMBED_BACKEND=local)
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
COLLECTION = os.getenv("QDRANT_COLLECTION", "awards_api")
QDRANT_URL = os.getenv("QDRANT_URL")            # empty -> local folder
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_LOCAL_PATH = DATA_DIR / "qdrant"

TOP_K = int(os.getenv("TOP_K", "4"))
FETCH_K = int(os.getenv("FETCH_K", "20"))      # candidates per search before fusion / rerank
SEARCH_MODE = os.getenv("SEARCH_MODE", "dense")          # dense | sparse | hybrid
RERANK = os.getenv("RERANK", "false").lower() == "true"
# Schedules are appendices (rate tables, classification definitions). The rules live in the main
# clauses, so award questions skip them by default. Pay numbers come from the calculator, not here.
SEARCH_SCHEDULES = os.getenv("SEARCH_SCHEDULES", "false").lower() == "true"

# embeddings: "api" = bge-m3 via OpenRouter (prod), "local" = same model on this machine (offline)
EMBED_BACKEND = os.getenv("EMBED_BACKEND", "api")
EMBED_API_BASE = os.getenv("EMBED_API_BASE", "https://openrouter.ai/api/v1")
EMBED_API_KEY = os.getenv("EMBED_API_KEY")
EMBED_API_MODEL = os.getenv("EMBED_API_MODEL", "baai/bge-m3")

# LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
# offline keyword enrichment (ingest/enrich.py): a separate model, so a big batch job never
# uses up the daily token limit of the model the app answers with
ENRICH_MODEL = os.getenv("ENRICH_MODEL", "openai/gpt-oss-20b")
DEFAULT_AWARD = os.getenv("DEFAULT_AWARD", "MA000009")
# "today" for shift dates: Australian time, not the server's clock (cloud servers run on UTC)
TIMEZONE = os.getenv("TIMEZONE", "Australia/Melbourne")