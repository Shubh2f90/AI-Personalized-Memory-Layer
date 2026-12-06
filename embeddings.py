"""
embeddings.py
Computes dense text embeddings using sentence-transformers (all-MiniLM-L6-v2).

Kept separate from memory_db.py so database storage stays decoupled from ML model
loading, and tests can mock embed_text/embed_texts without downloading weights.
"""

from __future__ import annotations

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_model = None


def get_embedding_model():
    """Load and cache the SentenceTransformer model on first use."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_text(text: str) -> list[float]:
    """Return a normalized 384-dimensional embedding vector for a single string."""
    clean = (text or "").strip()
    if not clean:
        raise ValueError("Cannot embed an empty string.")
    vector = get_embedding_model().encode(clean, normalize_embeddings=True)
    return [float(x) for x in vector]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of non-empty strings into normalized 384-d float vectors."""
    if not texts:
        return []
    cleaned = [(t or "").strip() for t in texts]
    if any(not t for t in cleaned):
        raise ValueError("Cannot embed empty strings in batch.")
    vectors = get_embedding_model().encode(cleaned, normalize_embeddings=True)
    return [[float(x) for x in vec] for vec in vectors]
