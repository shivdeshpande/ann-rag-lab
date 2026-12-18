"""All tunable knobs in one place. Override any of them with env vars."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PDF_DIR = DATA / "pdfs"
CHUNKS = DATA / "chunks.jsonl"
INDEX_DIR = DATA / "index"
MANIFEST = DATA / "papers.json"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
GEN_MODEL = os.getenv("GEN_MODEL", "qwen3:4b")      # answers questions
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen3:8b")  # grades faithfulness/correctness

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", 220))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 40))
TOP_K = int(os.getenv("TOP_K", 5))
RETRIEVER = os.getenv("RETRIEVER", "hybrid")  # bm25 | dense | hybrid
