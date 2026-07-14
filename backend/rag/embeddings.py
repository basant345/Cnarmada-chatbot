"""
Embedding provider abstraction.

Default: fastembed — runs a small ONNX model (BAAI/bge-small-en-v1.5,
384 dimensions) fully on CPU with no PyTorch dependency. This keeps
memory usage low enough for Render's free tier (~200-300MB RSS vs.
1GB+ for a torch-based sentence-transformers install).

Swappable to OpenAI or Gemini embeddings via EMBEDDING_PROVIDER if you
later move off the free tier and want higher-quality embeddings.
"""
from config import Config

_model = None


def _get_fastembed_model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding
        _model = TextEmbedding(model_name=Config.EMBEDDING_MODEL)
    return _model


def embed_texts(texts):
    """Returns a list of embedding vectors (list[float]) for a list of strings."""
    if not texts:
        return []

    provider = Config.EMBEDDING_PROVIDER

    if provider == "fastembed":
        model = _get_fastembed_model()
        return [vec.tolist() for vec in model.embed(texts)]

    elif provider == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=Config.OPENAI_API_KEY)
        resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [d.embedding for d in resp.data]

    elif provider == "gemini":
        from google import genai
        client = genai.Client(api_key=Config.GEMINI_API_KEY)
        result = client.models.embed_content(model="text-embedding-004", contents=texts)
        return [e.values for e in result.embeddings]

    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {provider}")


def embed_query(text):
    """Convenience wrapper for embedding a single query string."""
    return embed_texts([text])[0]


def embedding_dim():
    """Dimension of the vectors produced by the current provider/model."""
    if Config.EMBEDDING_PROVIDER == "fastembed":
        return 384  # bge-small-en-v1.5
    elif Config.EMBEDDING_PROVIDER == "openai":
        return 1536  # text-embedding-3-small
    elif Config.EMBEDDING_PROVIDER == "gemini":
        return 768  # text-embedding-004
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {Config.EMBEDDING_PROVIDER}")
