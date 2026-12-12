"""Persistence backends (SQLite and ChromaDB) for TP-MLE."""

from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import (
    DEFAULT_EMBEDDING_MODEL_ID,
    BaseEmbeddingBackend,
    BaseVectorStore,
    ChromaVectorStore,
    SentenceTransformerEmbeddingBackend,
    VectorSearchHit,
)

__all__ = [
    "BaseEmbeddingBackend",
    "BaseVectorStore",
    "ChromaVectorStore",
    "DEFAULT_EMBEDDING_MODEL_ID",
    "SQLiteMemoryStore",
    "SentenceTransformerEmbeddingBackend",
    "VectorSearchHit",
]
