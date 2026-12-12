"""Deliberately simplified conventional vector-RAG memory baseline for fair evaluation.

Note:
    This baseline represents a simplified conventional memory pipeline (vector +
    lexical retrieval without contradiction detection, Bayesian updates, conflict
    tracking, temporal decay, task gating, or doubt checking). It does not
    represent every existing RAG or agent-memory architecture.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import uuid

from tp_mle.context.context_builder import _normalize_fact_key
from tp_mle.context.token_counter import ApproximateTokenCounter, BaseTokenCounter
from tp_mle.extraction.fact_extractor import FactExtractor
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.retrieval.hybrid_retriever import compute_keyword_score
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import BaseEmbeddingBackend, ChromaVectorStore


@dataclass
class BaselineContextOutput:
    """Normalized output structure matching TP-MLE's context slots for metric scoring."""

    confirmed_facts: list[str]
    unverified_facts: list[str]
    context_text: str
    estimated_tokens: int


class ConventionalMemoryBaseline:
    """Simplified conventional memory system sharing identical base primitives."""

    def __init__(
        self,
        db_path: Path,
        *,
        embedding_backend: BaseEmbeddingBackend,
        fact_extractor: FactExtractor | None = None,
        token_counter: BaseTokenCounter | None = None,
        semantic_weight: float = 0.70,
        keyword_weight: float = 0.30,
        max_tokens: int = 800,
    ) -> None:
        self.store = SQLiteMemoryStore(db_path)
        self.vector_store = ChromaVectorStore(
            embedding_backend=embedding_backend,
            collection_name=f"baseline_{uuid.uuid4().hex}",
        )
        self.fact_extractor = (
            fact_extractor if fact_extractor is not None else FactExtractor()
        )
        self.token_counter: BaseTokenCounter = (
            token_counter if token_counter is not None else ApproximateTokenCounter()
        )
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
        self.max_tokens = max_tokens

    def ingest(
        self,
        text: str,
        *,
        source: str = "user",
        timestamp: datetime | None = None,
    ) -> list[Memory]:
        """Extract and store all facts as ACTIVE without conflict or trust filtering."""
        candidates = self.fact_extractor.extract_memories(
            text, source=source, timestamp=timestamp
        )
        if not candidates:
            return []
        for mem in candidates:
            self.store.insert_memory(mem)
        self.vector_store.upsert_memories(candidates)
        return candidates

    def retrieve_context(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_tokens: int | None = None,
    ) -> BaselineContextOutput:
        """Retrieve top-k memories by similarity/keyword alone and pack flatly."""
        budget = self.max_tokens if max_tokens is None else max_tokens
        active = self.store.list_active_memories()
        if not active:
            return BaselineContextOutput(
                confirmed_facts=[],
                unverified_facts=[],
                context_text="",
                estimated_tokens=0,
            )

        vector_hits = self.vector_store.search(
            query,
            top_k=max(top_k * 3, 20),
            status=MemoryStatus.ACTIVE,
        )
        sem_by_id = {h.memory_id: h.similarity_score for h in vector_hits}

        scored: list[tuple[float, Memory]] = []
        for mem in active:
            sem = sem_by_id.get(mem.memory_id, 0.0)
            kw = compute_keyword_score(query, mem)
            if sem == 0.0 and kw == 0.0:
                continue
            relevance = self.semantic_weight * sem + self.keyword_weight * kw
            scored.append((relevance, mem))

        scored.sort(key=lambda pair: (-pair[0], pair[1].memory_id))
        top_memories = [mem for _, mem in scored[:top_k]]

        included_facts: list[str] = []
        seen_norm: set[str] = set()
        lines: list[str] = ["## Retrieved Memory Context"]
        for mem in top_memories:
            norm = _normalize_fact_key(mem.fact)
            if norm in seen_norm:
                continue
            line = f"- [id={mem.memory_id} | slot={mem.slot_key} | source={mem.source}] {mem.fact}"
            candidate_text = "\n".join([*lines, line])
            if self.token_counter.count_tokens(candidate_text) <= budget:
                lines.append(line)
                included_facts.append(mem.fact)
                seen_norm.add(norm)

        rendered = "\n".join(lines) if included_facts else ""
        return BaselineContextOutput(
            confirmed_facts=included_facts,
            unverified_facts=[],  # Conventional baseline makes no verified/unverified distinction
            context_text=rendered,
            estimated_tokens=self.token_counter.count_tokens(rendered),
        )
