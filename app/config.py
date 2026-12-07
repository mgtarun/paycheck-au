"""Settings for the whole app. Change values here or in .env, never in other files."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

# retrieval
DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-m3")
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
COLLECTION = os.getenv("QDRANT_COLLECTION", "awards")
QDRANT_URL = os.getenv("QDRANT_URL")            # empty -> local folder
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_LOCAL_PATH = DATA_DIR / "qdrant"

TOP_K = int(os.getenv("TOP_K", "4"))
FETCH_K = int(os.getenv("FETCH_K", "20"))      # candidates per search before fusion / rerank
SEARCH_MODE = os.getenv("SEARCH_MODE", "dense")          # dense | sparse | hybrid
RERANK = os.getenv("RERANK", "false").lower() == "true"

# LLM
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
DEFAULT_AWARD = os.getenv("DEFAULT_AWARD", "MA000009")