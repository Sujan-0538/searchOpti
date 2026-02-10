"""
Centralized configuration for the Agentic RAG system.
All shared constants are defined here. No module should hardcode these values.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── Embedding Model ──────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ── ChromaDB ─────────────────────────────────────────────────
CHROMA_DB_DIR = os.path.join("data", "chroma_db")
COLLECTION_NAME = "internal_knowledge"

# ── Data Paths ───────────────────────────────────────────────
RAW_DATA_DIR = os.path.join("data", "raw")

# ── Chunking ─────────────────────────────────────────────────
CHUNK_SIZE_WORDS = 500
CHUNK_OVERLAP_WORDS = 50

# ── Retrieval ────────────────────────────────────────────────
DEFAULT_TOP_K = 3
DISTANCE_THRESHOLD = 1.5  # L2 distance cutoff for relevance filtering

# ── Grounding ────────────────────────────────────────────────
GROUNDING_OVERLAP_THRESHOLD = 0.3  # Minimum word overlap ratio per sentence

# ── LLM ──────────────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 1024
