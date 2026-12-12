"""Embedding backends and ChromaDB vector index wrapper for TP-MLE.

SQLite remains the authoritative source of truth for memory lifecycle state,
confidence, and provenance. ChromaDB serves strictly as a semantic index, and
embeddings are always computed explicitly via BaseEmbeddingBackend so ChromaDB
never downloads its default embedding model automatically.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
import threading
from typing import Any

from pydantic import BaseModel, Field

from tp_mle.config import configure_hf_cache
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore

DEFAULT_EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_SLOT_EMBEDDING_DESCRIPTIONS: dict[str, str] = {
    "project.frontend_framework": (
        "frontend web application UI framework component view navbar layout styling"
    ),
    "project.backend_framework": (
        "backend API server REST endpoint routing authentication middleware"
    ),
    "project.database": (
        "database SQL relational NoSQL cache persistence storage query latency"
    ),
    "project.tech_stack": "software technology stack engineering tools",
    "user.preferred_language": "preferred programming language software coding",
    "team.lead": "team lead engineering manager supervisor reporting",
    "user.role": "user job role title engineering profile",
    "user.location": "personal residence home city location",
    "user.name": "user personal name identity",
    "project.deadline": "project release deadline due date milestone schedule",
    "project.status": "project current progress status milestone",
}


class BaseEmbeddingFormatter(ABC):
    """Abstract formatter turning a Memory into the text encoded for vector search."""

    @abstractmethod
    def format(self, memory: Memory) -> str:
        """Return the string representation to embed for `memory`."""


class StructuredEmbeddingFormatter(BaseEmbeddingFormatter):
    """Enriches structured non-general memories with domain and slot descriptions.

    Raw `Memory.fact` remains untouched for display, ContextBuilder, and NLI.
    `general.fact` memories stay unenriched by default to avoid inflating distractor matches.
    """

    def __init__(
        self,
        slot_descriptions: Mapping[str, str] | None = None,
        *,
        enrich_general: bool = False,
    ) -> None:
        self.slot_descriptions = (
            dict(DEFAULT_SLOT_EMBEDDING_DESCRIPTIONS)
            if slot_descriptions is None
            else dict(slot_descriptions)
        )
        self.enrich_general = enrich_general

    def format(self, memory: Memory) -> str:
        slot = memory.slot_key.strip()
        if slot == "general.fact" and not self.enrich_general:
            return memory.fact

        desc = self.slot_descriptions.get(slot)
        if not desc:
            if slot == "general.fact":
                return memory.fact
            readable_slot = slot.replace(".", " ").replace("_", " ")
            return f"{memory.fact} ({memory.domain}: {readable_slot})"
        return f"{memory.fact} ({memory.domain}: {desc})"


class BaseEmbeddingBackend(ABC):
    """Abstract interface for text embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a sequence of texts into dense float vectors."""

    def embed_query(self, query: str) -> list[float]:
        """Encode a single query string into a dense float vector."""
        vectors = self.embed_texts([query])
        if not vectors:
            raise ValueError("Embedding backend returned no vector for query.")
        return vectors[0]


class SentenceTransformerEmbeddingBackend(BaseEmbeddingBackend):
    """Lazy-loading SentenceTransformers embedding backend."""

    def __init__(
        self,
        model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
        device: str | None = None,
        model: Any = None,
        cache_folder: str | Path | None = None,
        local_files_only: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._model = model
        self.cache_folder = Path(cache_folder) if cache_folder is not None else None
        self.local_files_only = local_files_only
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        """Return True when the SentenceTransformer model is initialized."""
        return self._model is not None

    def warm_up(self) -> None:
        """Eagerly load the SentenceTransformer model into memory."""
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        """Load the SentenceTransformer model only when first needed."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is None:
                if self.cache_folder is not None:
                    configure_hf_cache(self.cache_folder)

                from sentence_transformers import SentenceTransformer

                st_kwargs: dict[str, Any] = {"device": self.device}
                if self.cache_folder is not None:
                    st_kwargs["cache_folder"] = str(self.cache_folder)
                if self.local_files_only:
                    st_kwargs["local_files_only"] = True

                self._model = SentenceTransformer(self.model_id, **st_kwargs)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into normalized float vectors."""
        text_list = list(texts)
        if not text_list:
            return []

        self._ensure_loaded()
        assert self._model is not None

        encoded = self._model.encode(
            text_list,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [[float(x) for x in row] for row in encoded]


class VectorSearchHit(BaseModel):
    """Single semantic match returned by a vector store."""

    memory_id: str
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    distance: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseVectorStore(ABC):
    """Abstract vector index interface for TP-MLE."""

    @abstractmethod
    def upsert_memory(self, memory: Memory) -> None:
        """Insert or update a single memory in the vector index."""

    @abstractmethod
    def upsert_memories(self, memories: Sequence[Memory]) -> None:
        """Insert or update a batch of memories in the vector index."""

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        domain: str | None = None,
        slot_key: str | None = None,
        status: MemoryStatus | str | None = MemoryStatus.ACTIVE,
    ) -> list[VectorSearchHit]:
        """Return top-k semantically similar memory IDs matching metadata filters."""

    @abstractmethod
    def delete_memory(self, memory_id: str) -> None:
        """Remove a memory entry from the vector index if present."""

    @abstractmethod
    def update_memory_status(
        self, memory_id: str, new_status: MemoryStatus | str
    ) -> bool:
        """Update the indexed status metadata for a memory without re-embedding."""

    @abstractmethod
    def sync_from_store(self, store: SQLiteMemoryStore) -> dict[str, int]:
        """Synchronize vector index entries with authoritative SQLite active records."""


class ChromaVectorStore(BaseVectorStore):
    """ChromaDB-backed semantic index supporting PersistentClient and EphemeralClient."""

    def __init__(
        self,
        embedding_backend: BaseEmbeddingBackend,
        *,
        collection_name: str = "tp_mle_memories",
        persist_directory: str | Path | None = None,
        client: Any = None,
        embedding_formatter: BaseEmbeddingFormatter | Callable[[Memory], str] | None = None,
    ) -> None:
        self.embedding_backend = embedding_backend
        self.collection_name = collection_name
        self.persist_directory = (
            Path(persist_directory) if persist_directory is not None else None
        )
        self.embedding_formatter = embedding_formatter

        if client is not None:
            self._client = client
        else:
            import chromadb
            from chromadb.config import Settings

            settings = Settings(anonymized_telemetry=False)
            if self.persist_directory is not None:
                self.persist_directory.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self.persist_directory),
                    settings=settings,
                )
            else:
                self._client = chromadb.EphemeralClient(settings=settings)

        # embedding_function=None ensures ChromaDB never downloads its default ONNX model.
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _memory_metadata(memory: Memory) -> dict[str, str]:
        """Extract indexable metadata fields from a Memory."""
        return {
            "slot_key": memory.slot_key,
            "domain": memory.domain,
            "status": memory.status.value,
        }

    @staticmethod
    def _build_where_filter(
        *,
        domain: str | None = None,
        slot_key: str | None = None,
        status: MemoryStatus | str | None = MemoryStatus.ACTIVE,
    ) -> dict[str, Any] | None:
        """Build a ChromaDB metadata filter dict compatible with 0, 1, or N clauses."""
        conditions: list[dict[str, str]] = []
        if status is not None:
            normalized_status = MemoryStatus(status).value
            conditions.append({"status": normalized_status})
        if domain is not None:
            conditions.append({"domain": domain})
        if slot_key is not None:
            conditions.append({"slot_key": slot_key})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def count(self) -> int:
        """Return total number of entries currently indexed in ChromaDB."""
        return int(self._collection.count())

    def list_ids(self) -> list[str]:
        """Return all memory IDs currently stored in the ChromaDB collection."""
        result = self._collection.get(include=[])
        return [str(item) for item in result.get("ids", [])]

    def upsert_memory(self, memory: Memory) -> None:
        """Index or update a single memory using explicit embeddings."""
        self.upsert_memories([memory])

    def _format_embedding_text(self, memory: Memory) -> str:
        if self.embedding_formatter is None:
            return memory.fact
        if isinstance(self.embedding_formatter, BaseEmbeddingFormatter):
            return self.embedding_formatter.format(memory)
        return self.embedding_formatter(memory)

    def upsert_memories(self, memories: Sequence[Memory]) -> None:
        """Index or update a batch of memories using explicit embeddings."""
        memory_list = list(memories)
        if not memory_list:
            return

        embed_inputs = [self._format_embedding_text(m) for m in memory_list]
        embeddings = self.embedding_backend.embed_texts(embed_inputs)
        self._collection.upsert(
            ids=[m.memory_id for m in memory_list],
            embeddings=embeddings,
            documents=[m.fact for m in memory_list],
            metadatas=[self._memory_metadata(m) for m in memory_list],
        )

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        domain: str | None = None,
        slot_key: str | None = None,
        status: MemoryStatus | str | None = MemoryStatus.ACTIVE,
    ) -> list[VectorSearchHit]:
        """Query ChromaDB with an explicit query embedding and metadata filters."""
        if top_k <= 0 or not query.strip():
            return []

        total = self.count()
        if total == 0:
            return []

        query_vector = self.embedding_backend.embed_query(query)
        where_filter = self._build_where_filter(
            domain=domain, slot_key=slot_key, status=status
        )
        n_results = min(top_k, total)

        raw = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n_results,
            where=where_filter,
            include=["distances", "metadatas"],
        )

        ids = raw.get("ids", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        metadatas = raw.get("metadatas", [[]])[0]

        hits: list[VectorSearchHit] = []
        for mem_id, dist, meta in zip(ids, distances, metadatas):
            dist_float = float(dist)
            # Cosine distance d = 1 - cos(theta); clamp orthogonal/opposite to [0, 1].
            similarity = min(1.0, max(0.0, 1.0 - dist_float))
            hits.append(
                VectorSearchHit(
                    memory_id=str(mem_id),
                    similarity_score=similarity,
                    distance=dist_float,
                    metadata=dict(meta or {}),
                )
            )
        return hits

    def delete_memory(self, memory_id: str) -> None:
        """Delete a memory entry from ChromaDB if it exists."""
        existing = self._collection.get(ids=[memory_id], include=[])
        if existing.get("ids"):
            self._collection.delete(ids=[memory_id])

    def update_memory_status(
        self, memory_id: str, new_status: MemoryStatus | str
    ) -> bool:
        """Update indexed status metadata for a memory; return True if entry existed."""
        normalized_status = MemoryStatus(new_status).value
        existing = self._collection.get(ids=[memory_id], include=["metadatas"])
        if not existing.get("ids"):
            return False

        metadatas = existing.get("metadatas") or [{}]
        current_meta = dict(metadatas[0] or {})
        current_meta["status"] = normalized_status
        self._collection.update(ids=[memory_id], metadatas=[current_meta])
        return True

    def sync_from_store(self, store: SQLiteMemoryStore) -> dict[str, int]:
        """Synchronize ChromaDB so it contains only authoritative ACTIVE SQLite memories."""
        active_memories = store.list_active_memories()
        active_ids = {m.memory_id for m in active_memories}

        existing_ids = set(self.list_ids())
        stale_ids = sorted(existing_ids - active_ids)

        if stale_ids:
            self._collection.delete(ids=stale_ids)
        if active_memories:
            self.upsert_memories(active_memories)

        return {"upserted": len(active_memories), "deleted": len(stale_ids)}
