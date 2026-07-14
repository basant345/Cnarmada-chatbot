"""
Central configuration for the cNarmada RAG chatbot backend.
All values are overridable via environment variables (see .env.example).
"""
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # --- Paths -------------------------------------------------------------
    REPORTS_DIR = os.environ.get(
        "REPORTS_DIR", os.path.join(BASE_DIR, "data", "reports")
    )
    INDEX_DIR = os.environ.get(
        "INDEX_DIR", os.path.join(BASE_DIR, "data", "index")
    )
    FAISS_INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
    METADATA_PATH = os.path.join(INDEX_DIR, "metadata.json")
    MANIFEST_PATH = os.path.join(INDEX_DIR, "manifest.json")  # tracks which files are already indexed (incremental)

    # --- Chunking ------------------------------------------------------------
    CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 900))       # characters
    CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 150))  # characters

    # --- Retrieval -----------------------------------------------------------
    TOP_K = int(os.environ.get("TOP_K", 5))
    MIN_SIMILARITY = float(os.environ.get("MIN_SIMILARITY", 0.25))  # below this, treat as "not found"

    # --- Embeddings ------------------------------------------------------------
    # ONNX model via fastembed - no torch dependency, small memory footprint.
    EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    EMBEDDING_PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "fastembed")  # fastembed | openai | gemini
    # How many chunks to embed per batch during ingestion. Lower this (e.g. to 4-8)
    # on machines with limited RAM if you see onnxruntime "Failed to allocate memory"
    # errors during `python -m rag.ingest`.
    EMBED_BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE", 16))

    # --- LLM ------------------------------------------------------------------
    # Supported providers: groq | openai | gemini | ollama
    # LLM_PROVIDER is tried first. If it fails (error, rate limit, timeout),
    # the app automatically tries each provider listed in LLM_FALLBACK_PROVIDERS,
    # in order, before giving up.
    LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "gemini")
    LLM_FALLBACK_PROVIDERS = [
        p.strip() for p in os.environ.get("LLM_FALLBACK_PROVIDERS", "groq").split(",") if p.strip()
    ]

    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
    GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
    OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")

    LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", 0.2))
    LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", 1536))
    LLM_TIMEOUT_SECONDS = int(os.environ.get("LLM_TIMEOUT_SECONDS", 30))

    # --- Server ----------------------------------------------------------------
    CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*").split(",")
    MAX_CONTENT_LENGTH = 5 * 1024 * 1024  # 5 MB — protects free-tier memory from huge request bodies

    # --- Admin (used only by the optional upload endpoint) ----------------------
    ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")
