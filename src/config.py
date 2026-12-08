import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "osha_chunks.jsonl"
EMBEDDINGS_PATH = ROOT_DIR / "data" / "processed" / "osha_embeddings.json"

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip()
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "gemini-3.5-flash-lite").strip()

# Retrieval & out-of-scope refusal thresholds
TOP_K = 5
MIN_COSINE_SCORE = 0.67
MIN_BM25_SCORE = 4.5