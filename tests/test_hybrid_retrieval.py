"""Deterministic unit tests for ChromaVectorStore, TaskRelevanceGate, DoubtChecker, and HybridRetriever."""

from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

from tp_mle.decay.temporal_decay import TemporalDecayCalculator
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.retrieval import (
    DoubtAction,
    DoubtChecker,
    HybridRetriever,
    RetrievalQuery,
    RetrievalResult,
    TaskRelevanceGate,
)
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import (
    DEFAULT_EMBEDDING_MODEL_ID,
    BaseEmbeddingBackend,
    ChromaVectorStore,
    SentenceTransformerEmbeddingBackend,
)


class _DeterministicMockEmbeddingBackend(BaseEmbeddingBackend):
    """Offline deterministic 4D topic-vector embedding backend for unit tests.

    Dimensions represent:
        [0]: frontend / Angular / UI components
        [1]: backend / Python / scripting / API
        [2]: biology / microbiology / science
        [3]: team / management / general
    """

    def _vector_for_text(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.0, 0.0, 0.0, 0.0]

        if any(
            kw in lowered
            for kw in ("angular", "frontend", "component", "ui", "client-side", "spa")
        ):
            vec[0] += 1.0
        if any(
            kw in lowered
            for kw in ("python", "fastapi", "backend", "script", "server", "automation")
        ):
            vec[1] += 1.0
        if any(
            kw in lowered
            for kw in ("microbiology", "biology", "bacteria", "cell", "lab")
        ):
            vec[2] += 1.0
        if any(kw in lowered for kw in ("arjun", "team lead", "manager", "email")):
            vec[3] += 1.0

        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            # Orthogonal unit fallback along dim 3 with tiny weight
            return [0.0, 0.0, 0.0, 1.0]
        return [v / norm for v in vec]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector_for_text(t) for t in texts]


def _make_memory(
    *,
    memory_id: str | None = None,
    fact: str,
    slot_key: str = "general.fact",
    domain: str = "general",
    confidence: float = 0.90,
    timestamp: datetime | None = None,
    last_verified_at: datetime | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> Memory:
    return Memory(
        memory_id=memory_id or str(uuid.uuid4()),
        fact=fact,
        slot_key=slot_key,
        domain=domain,
        source="user",
        source_trust=0.90,
        confidence=confidence,
        timestamp=timestamp or datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc),
        last_verified_at=last_verified_at,
        status=status,
    )


@pytest.fixture
def sqlite_store(tmp_path: Path) -> SQLiteMemoryStore:
    return SQLiteMemoryStore(tmp_path / "retrieval_test.db")


@pytest.fixture
def embedding_backend() -> _DeterministicMockEmbeddingBackend:
    return _DeterministicMockEmbeddingBackend()


@pytest.fixture
def vector_store(
    embedding_backend: _DeterministicMockEmbeddingBackend,
) -> ChromaVectorStore:
    return ChromaVectorStore(
        embedding_backend=embedding_backend,
        collection_name=f"test_{uuid.uuid4().hex}",
    )


def test_semantic_retrieval_matches_synonymous_meaning(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    created = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    # Contains no word "component" or "frontend" directly, only "SPA client-side UI"
    mem_ui = _make_memory(
        memory_id="mem-ui",
        fact="Our SPA client-side UI uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        timestamp=created,
    )
    mem_bio = _make_memory(
        memory_id="mem-bio",
        fact="User studies microbiology and bacteria.",
        slot_key="general.fact",
        domain="personal",
        timestamp=created,
    )
    sqlite_store.insert_memory(mem_ui)
    sqlite_store.insert_memory(mem_bio)
    vector_store.upsert_memories([mem_ui, mem_bio])

    retriever = HybridRetriever(store=sqlite_store, vector_store=vector_store)
    result = retriever.retrieve(
        RetrievalQuery(
            query="Build a frontend view",  # No keyword "Angular" or "SPA"
            current_time=created,
        )
    )

    assert [item.memory.memory_id for item in result.selected_memories] == ["mem-ui"]
    assert result.selected_memories[0].semantic_score == pytest.approx(1.0, abs=1e-5)
    assert result.selected_memories[0].keyword_score == pytest.approx(0.0)


def test_keyword_retrieval_works_without_vector_store(
    sqlite_store: SQLiteMemoryStore,
) -> None:
    created = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    mem_fastapi = _make_memory(
        memory_id="mem-be",
        fact="Backend API uses FastAPI.",
        slot_key="project.backend_framework",
        domain="engineering",
        timestamp=created,
    )
    sqlite_store.insert_memory(mem_fastapi)

    retriever = HybridRetriever(store=sqlite_store, vector_store=None)
    result = retriever.retrieve(
        RetrievalQuery(query="How is our FastAPI backend configured?", current_time=created)
    )

    assert [item.memory.memory_id for item in result.selected_memories] == ["mem-be"]
    assert result.selected_memories[0].semantic_score == pytest.approx(0.0)
    assert result.selected_memories[0].keyword_score > 0.30


def test_union_of_semantic_and_keyword_candidate_ids(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    created = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    # Matches semantically (dim 0: "UI"), zero keyword overlap with "Angular widget"
    mem_semantic_only = _make_memory(
        memory_id="mem-sem",
        fact="Our client-side SPA uses Material design.",
        slot_key="project.frontend_framework",
        domain="engineering",
        timestamp=created,
    )
    # Matches by exact keyword "widget" (not in semantic topic map -> dim 3 orthogonal)
    mem_keyword_only = _make_memory(
        memory_id="mem-kw",
        fact="Custom dashboard widget uses chart configuration.",
        slot_key="project.frontend_framework",
        domain="engineering",
        timestamp=created,
    )
    sqlite_store.insert_memory(mem_semantic_only)
    sqlite_store.insert_memory(mem_keyword_only)
    vector_store.upsert_memories([mem_semantic_only, mem_keyword_only])

    # Limit Chroma to top_k=1 (only returns mem-sem) so union must bring in mem-kw via keywords
    retriever = HybridRetriever(
        store=sqlite_store,
        vector_store=vector_store,
        vector_candidate_multiplier=1,
        task_gate=TaskRelevanceGate(min_task_relevance=0.10),
    )
    result = retriever.retrieve(
        RetrievalQuery(
            query="Angular widget",
            top_k=1,  # vector search limited to 1*1=1 hit, final top_k=1; set top_k=2 below
            current_time=created,
        )
    )
    assert result.total_candidates == 2

    # With top_k=2 and multiplier=1, vector returns 1 or 2; verify both appear via union
    result_both = retriever.retrieve(
        RetrievalQuery(query="Angular widget", top_k=2, current_time=created)
    )
    assert {item.memory.memory_id for item in result_both.selected_memories} == {
        "mem-sem",
        "mem-kw",
    }


def test_hybrid_ranking_and_score_normalization(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    created = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    mem_exact_and_sem = _make_memory(
        memory_id="mem-both",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        confidence=0.90,
        timestamp=created,
    )
    mem_sem_only = _make_memory(
        memory_id="mem-sem-only",
        fact="Project client-side UI uses TypeScript.",
        slot_key="project.frontend_framework",
        domain="engineering",
        confidence=0.90,
        timestamp=created,
    )
    sqlite_store.insert_memory(mem_exact_and_sem)
    sqlite_store.insert_memory(mem_sem_only)
    vector_store.upsert_memories([mem_exact_and_sem, mem_sem_only])

    retriever = HybridRetriever(store=sqlite_store, vector_store=vector_store)
    result = retriever.retrieve(
        RetrievalQuery(query="Help me write an Angular component.", current_time=created)
    )

    assert [item.memory.memory_id for item in result.selected_memories] == [
        "mem-both",
        "mem-sem-only",
    ]
    top_item = result.selected_memories[0]
    expected_r = 0.70 * top_item.semantic_score + 0.30 * top_item.keyword_score
    expected_final = 0.70 * expected_r + 0.30 * top_item.effective_confidence
    assert top_item.relevance_score == pytest.approx(expected_r, abs=1e-9)
    assert top_item.final_score == pytest.approx(expected_final, abs=1e-9)
    assert 0.0 <= top_item.final_score <= 1.0

    # Invalid weights that do not sum to 1.0 (which would double-count) must be rejected
    with pytest.raises(ValueError):
        HybridRetriever(store=sqlite_store, semantic_weight=0.80, keyword_weight=0.50)
    with pytest.raises(ValueError):
        HybridRetriever(store=sqlite_store, relevance_weight=0.60, confidence_weight=0.60)


def test_metadata_filtering_excludes_inactive_and_respects_hard_filters(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    created = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    active_fe = _make_memory(
        memory_id="fe-active",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        timestamp=created,
    )
    superseded_fe = _make_memory(
        memory_id="fe-old",
        fact="Project frontend uses React.",
        slot_key="project.frontend_framework",
        domain="engineering",
        status=MemoryStatus.SUPERSEDED,
        timestamp=created,
    )
    suppressed_fe = _make_memory(
        memory_id="fe-supp",
        fact="Project frontend uses Vue.",
        slot_key="project.frontend_framework",
        domain="engineering",
        status=MemoryStatus.SUPPRESSED,
        timestamp=created,
    )
    active_be = _make_memory(
        memory_id="be-active",
        fact="Project backend uses Python FastAPI.",
        slot_key="project.backend_framework",
        domain="engineering",
        timestamp=created,
    )
    for m in (active_fe, superseded_fe, suppressed_fe, active_be):
        sqlite_store.insert_memory(m)
    vector_store.upsert_memories([active_fe, superseded_fe, suppressed_fe, active_be])

    retriever = HybridRetriever(store=sqlite_store, vector_store=vector_store)
    result = retriever.retrieve(
        RetrievalQuery(
            query="Help me write an Angular component",
            domain="engineering",
            slot_key="project.frontend_framework",
            current_time=created,
        )
    )

    assert [item.memory.memory_id for item in result.selected_memories] == ["fe-active"]
    assert result.total_candidates == 1


def test_temporal_decay_and_bayesian_override_integration(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    jan = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    apr = jan + timedelta(days=90)  # 1 half-life for technology_stack (90d)

    older_mem = _make_memory(
        memory_id="mem-older",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        confidence=0.90,
        timestamp=jan,
    )
    newer_mem = _make_memory(
        memory_id="mem-newer",
        fact="Project frontend uses Angular and RxJS.",
        slot_key="project.frontend_framework",
        domain="engineering",
        confidence=0.90,
        timestamp=apr,
    )
    sqlite_store.insert_memory(older_mem)
    sqlite_store.insert_memory(newer_mem)
    vector_store.upsert_memories([older_mem, newer_mem])

    retriever = HybridRetriever(
        store=sqlite_store,
        vector_store=vector_store,
        decay_calculator=TemporalDecayCalculator(),
    )
    res = retriever.retrieve(
        RetrievalQuery(query="Angular frontend", current_time=apr)
    )

    # mem-newer (0.90) passes doubt check; mem-older (0.45) requires verification
    assert [i.memory.memory_id for i in res.selected_memories] == ["mem-newer"]
    assert res.selected_memories[0].effective_confidence == pytest.approx(0.90)
    assert [i.memory.memory_id for i in res.verification_required] == ["mem-older"]
    assert res.verification_required[0].effective_confidence == pytest.approx(
        0.45, abs=1e-9
    )

    # With higher checking cost tolerance, both enter selected_memories and newer ranks first
    res_ranked = retriever.retrieve(
        RetrievalQuery(
            query="Angular frontend", current_time=apr, cost_of_checking=0.35
        )
    )
    assert [i.memory.memory_id for i in res_ranked.selected_memories] == [
        "mem-newer",
        "mem-older",
    ]
    assert (
        res_ranked.selected_memories[0].final_score
        > res_ranked.selected_memories[1].final_score
    )

    # Module 4 Bayesian confidence override lowers mem-newer into VERIFY_BEFORE_USE
    # without mutating SQLite or Memory
    res_override = retriever.retrieve(
        RetrievalQuery(
            query="Angular frontend",
            current_time=apr,
            risk_level=0.60,
            cost_of_checking=0.25,
            confidence_overrides={"mem-newer": 0.40},
        )
    )
    by_verif = {i.memory.memory_id: i for i in res_override.verification_required}
    assert res_override.selected_memories == []
    assert set(by_verif) == {"mem-older", "mem-newer"}
    assert by_verif["mem-newer"].effective_confidence == pytest.approx(0.40)


def test_task_relevance_gating_blocks_unrelated_and_evaluates_preference_usefulness(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    created = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    mem_python = _make_memory(
        memory_id="mem-python",
        fact="User prefers Python.",
        slot_key="user.preferred_language",
        domain="preferences",
        confidence=0.90,
        timestamp=created,
    )
    mem_angular = _make_memory(
        memory_id="mem-angular",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        confidence=0.90,
        timestamp=created,
    )
    mem_bio = _make_memory(
        memory_id="mem-bio",
        fact="User studies microbiology.",
        slot_key="general.fact",
        domain="personal",
        confidence=0.95,
        timestamp=created,
    )
    for m in (mem_python, mem_angular, mem_bio):
        sqlite_store.insert_memory(m)
    vector_store.upsert_memories([mem_python, mem_angular, mem_bio])

    retriever = HybridRetriever(store=sqlite_store, vector_store=vector_store)

    # Case 1: Angular component task -> selects Angular, blocks microbiology & irrelevant Python preference
    angular_result = retriever.retrieve(
        RetrievalQuery(
            query="Help me write an Angular component.",
            task_domain="engineering",
            current_time=created,
        )
    )
    assert isinstance(angular_result, RetrievalResult)
    assert [i.memory.memory_id for i in angular_result.selected_memories] == [
        "mem-angular"
    ]
    blocked_ids = {i.memory.memory_id for i in angular_result.blocked_memories}
    assert "mem-bio" in blocked_ids or "mem-bio" not in {
        i.memory.memory_id for i in angular_result.selected_memories
    }
    assert "mem-python" not in {
        i.memory.memory_id for i in angular_result.selected_memories
    }

    # Case 2: Python scripting for an Angular project -> Python preference IS useful and allowed
    python_for_angular_result = retriever.retrieve(
        RetrievalQuery(
            query="Help me write a Python build script for our Angular project.",
            task_domain="engineering",
            current_time=created,
        )
    )
    selected_ids = {i.memory.memory_id for i in python_for_angular_result.selected_memories}
    assert "mem-angular" in selected_ids
    assert "mem-python" in selected_ids


def test_task_gate_does_not_auto_reject_purely_for_broad_domain_difference() -> None:
    gate = TaskRelevanceGate()
    personal_but_relevant = _make_memory(
        memory_id="mem-cross",
        fact="User manages Angular deployment keys personally.",
        domain="personal",
        confidence=0.90,
    )

    decision = gate.evaluate(
        memory=personal_but_relevant,
        query="Help me deploy an Angular app",
        relevance_score=0.70,
        effective_confidence=0.90,
        task_domain="engineering",
    )
    assert decision.domain_compatible is False
    assert decision.allowed is True

    # Below confidence floor (0.20) is always blocked
    low_conf_decision = gate.evaluate(
        memory=personal_but_relevant,
        query="Help me deploy an Angular app",
        relevance_score=0.90,
        effective_confidence=0.15,
        task_domain="engineering",
    )
    assert low_conf_decision.allowed is False


def test_doubt_checker_decisions_equality_boundary_and_validation() -> None:
    checker = DoubtChecker(default_risk=0.50, default_cost_of_checking=0.25)

    # Exact equality boundary: (1 - 0.50) * 0.50 = 0.25 <= 0.25 -> USE_DIRECTLY
    at_boundary = checker.check(belief=0.50)
    assert at_boundary.expected_error_cost == pytest.approx(0.25)
    assert at_boundary.passes_check is True
    assert at_boundary.action == DoubtAction.USE_DIRECTLY

    # Slightly below belief=0.50: (1 - 0.49) * 0.50 = 0.255 > 0.25 -> VERIFY_BEFORE_USE
    above_cost = checker.check(belief=0.49)
    assert above_cost.expected_error_cost == pytest.approx(0.255)
    assert above_cost.passes_check is False
    assert above_cost.action == DoubtAction.VERIFY_BEFORE_USE

    # High confidence passes even at high risk
    high_belief = checker.check(belief=0.90, risk=0.90, cost_of_checking=0.25)
    assert high_belief.action == DoubtAction.USE_DIRECTLY

    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            checker.check(belief=bad)
        with pytest.raises(ValueError):
            checker.check(belief=0.8, risk=bad)
        with pytest.raises(ValueError):
            checker.check(belief=0.8, cost_of_checking=bad)


def test_empty_results_handled_gracefully(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    retriever = HybridRetriever(store=sqlite_store, vector_store=vector_store)
    empty_res = retriever.retrieve("Help me write an Angular component.")

    assert empty_res.total_candidates == 0
    assert empty_res.selected_memories == []
    assert empty_res.verification_required == []
    assert empty_res.blocked_memories == []

    # Non-empty vector store where metadata filter matches nothing should not error
    mem = _make_memory(
        memory_id="only-fe",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
    )
    sqlite_store.insert_memory(mem)
    vector_store.upsert_memory(mem)

    filtered_res = retriever.retrieve(
        RetrievalQuery(query="Angular", domain="nonexistent_domain")
    )
    assert filtered_res.selected_memories == []
    assert filtered_res.total_candidates == 0


def test_sqlite_chromadb_consistency_and_persistent_client(
    tmp_path: Path,
    embedding_backend: _DeterministicMockEmbeddingBackend,
) -> None:
    sqlite_db = SQLiteMemoryStore(tmp_path / "sync.db")
    chroma_dir = tmp_path / "chroma_persist"
    persistent_vs = ChromaVectorStore(
        embedding_backend=embedding_backend,
        collection_name="sync_col",
        persist_directory=chroma_dir,
    )

    m_react = _make_memory(
        memory_id="m-react",
        fact="Project frontend uses React.",
        slot_key="project.frontend_framework",
        domain="engineering",
    )
    m_angular = _make_memory(
        memory_id="m-angular",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
    )
    sqlite_db.insert_memory(m_react)
    sqlite_db.insert_memory(m_angular)
    persistent_vs.upsert_memories([m_react, m_angular])
    assert persistent_vs.count() == 2

    # Supersede m-react ONLY in SQLite (simulating lagging Chroma index)
    sqlite_db.update_memory_status("m-react", MemoryStatus.SUPERSEDED)

    retriever = HybridRetriever(store=sqlite_db, vector_store=persistent_vs)
    res = retriever.retrieve(
        RetrievalQuery(
            query="Project frontend uses React or Angular",
            current_time=m_angular.timestamp,
        )
    )
    assert [i.memory.memory_id for i in res.selected_memories] == ["m-angular"]

    # Sync ChromaDB from authoritative SQLite store removes stale/inactive m-react
    sync_stats = persistent_vs.sync_from_store(sqlite_db)
    assert sync_stats == {"upserted": 1, "deleted": 1}
    assert persistent_vs.list_ids() == ["m-angular"]

    # Direct status metadata update also excludes inactive from Chroma search
    assert persistent_vs.update_memory_status("m-angular", MemoryStatus.SUPPRESSED) is True
    assert persistent_vs.update_memory_status("missing-id", MemoryStatus.ACTIVE) is False
    assert persistent_vs.search("Angular", status=MemoryStatus.ACTIVE) == []

    persistent_vs.delete_memory("m-angular")
    assert persistent_vs.count() == 0


def test_retrieval_does_not_mutate_memories_or_sqlite(
    sqlite_store: SQLiteMemoryStore,
    vector_store: ChromaVectorStore,
) -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    eval_now = created + timedelta(days=90)
    mem = _make_memory(
        memory_id="mem-static",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        confidence=0.90,
        timestamp=created,
    )
    sqlite_store.insert_memory(mem)
    vector_store.upsert_memory(mem)

    retriever = HybridRetriever(store=sqlite_store, vector_store=vector_store)
    res = retriever.retrieve(
        RetrievalQuery(
            query="Angular component",
            current_time=eval_now,
            confidence_overrides={"mem-static": 0.70},
        )
    )
    assert len(res.selected_memories) == 0
    assert len(res.verification_required) == 1
    assert res.verification_required[0].effective_confidence == pytest.approx(
        0.35, abs=1e-9
    )

    # Stored Memory and SQLite row must retain original values
    assert mem.confidence == pytest.approx(0.90)
    assert mem.timestamp == created
    assert mem.last_verified_at is None
    assert mem.status == MemoryStatus.ACTIVE

    persisted = sqlite_store.get_memory_by_id("mem-static")
    assert persisted is not None
    assert persisted.confidence == pytest.approx(0.90)
    assert persisted.timestamp == created
    assert persisted.last_verified_at is None
    assert persisted.status == MemoryStatus.ACTIVE


def test_sentence_transformer_backend_is_lazy_and_never_downloads_in_tests() -> None:
    backend = SentenceTransformerEmbeddingBackend()
    assert backend.model_id == DEFAULT_EMBEDDING_MODEL_ID
    assert backend._model is None

    class _FakeSTModel:
        def encode(
            self,
            texts: list[str],
            *,
            normalize_embeddings: bool,
            convert_to_numpy: bool,
        ) -> np.ndarray:
            assert normalize_embeddings is True
            assert convert_to_numpy is True
            return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

    mocked_backend = SentenceTransformerEmbeddingBackend(model=_FakeSTModel())
    vectors = mocked_backend.embed_texts(["Angular", "Python"])
    assert vectors == [[1.0, 0.0], [1.0, 0.0]]
    assert mocked_backend.embed_query("Angular") == [1.0, 0.0]
    assert mocked_backend.embed_texts([]) == []
