"""Unit and integration tests for Module 7B: AuditLogger and audit stores."""

from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import sqlite3
import uuid

import numpy as np
import pytest

from tp_mle.context import (
    AuditLogger,
    AuditLogRecord,
    BaseAuditStore,
    ContextBuilder,
    JsonlAuditStore,
    SQLiteAuditStore,
)
from tp_mle.decay.schemas import TemporalDecayResult
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.retrieval import (
    DoubtAction,
    DoubtCheckResult,
    HybridRetriever,
    RetrievalQuery,
    RetrievalResult,
    RetrievedMemoryItem,
    TaskGateDecision,
)
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import BaseEmbeddingBackend, ChromaVectorStore


def _sample_retrieval_and_context() -> tuple[str, RetrievalResult, object]:
    query = "Help me write an Angular component for Alice."
    ts = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    def _item(
        mem_id: str,
        fact: str,
        slot_key: str,
        domain: str,
        conf: float,
        score: float,
        allowed: bool,
        doubt_action: DoubtAction | None,
    ) -> RetrievedMemoryItem:
        mem = Memory(
            memory_id=mem_id,
            fact=fact,
            slot_key=slot_key,
            domain=domain,
            source="user",
            source_trust=0.90,
            confidence=conf,
            timestamp=ts,
        )
        decay = TemporalDecayResult(
            memory_id=mem_id,
            domain=domain,
            decay_category="technology_stack",
            original_confidence=conf,
            effective_confidence=conf,
            confidence_drop=0.0,
            half_life_days=90.0,
            decay_alpha=1.0,
            decay_beta=90.0,
            reference_timestamp=ts,
            evaluation_timestamp=ts,
            elapsed_days=0.0,
            explanation="No decay.",
        )
        gate = TaskGateDecision(
            allowed=allowed,
            domain_compatible=allowed,
            task_relevance=0.85 if allowed else 0.0,
            effective_confidence=conf,
            reason="Allowed." if allowed else "Blocked by task gate.",
        )
        doubt = (
            DoubtCheckResult(
                belief=conf,
                risk=0.50,
                cost_of_checking=0.25,
                expected_error_cost=(1.0 - conf) * 0.50,
                passes_check=(doubt_action == DoubtAction.USE_DIRECTLY),
                action=doubt_action,
                explanation="Doubt evaluated.",
            )
            if doubt_action is not None
            else None
        )
        return RetrievedMemoryItem(
            memory=mem,
            semantic_score=0.90 if allowed else 0.0,
            keyword_score=0.55 if allowed else 0.0,
            relevance_score=0.795 if allowed else 0.0,
            effective_confidence=conf,
            final_score=score,
            decay_result=decay,
            gate_decision=gate,
            doubt_check=doubt,
        )

    selected = _item(
        "m-ng",
        "SECRET_FACT_ANGULAR_PROJECT",
        "project.frontend_framework",
        "engineering",
        0.90,
        0.85,
        True,
        DoubtAction.USE_DIRECTLY,
    )
    verif = _item(
        "m-lead",
        "SECRET_FACT_TEAM_LEAD",
        "team.lead",
        "team",
        0.45,
        0.70,
        True,
        DoubtAction.VERIFY_BEFORE_USE,
    )
    blocked = _item(
        "m-bio",
        "SECRET_FACT_MICROBIOLOGY",
        "general.fact",
        "personal",
        0.95,
        0.285,
        False,
        None,
    )
    retrieval = RetrievalResult(
        query=query,
        resolved_task_domain="engineering",
        selected_memories=[selected],
        verification_required=[verif],
        blocked_memories=[blocked],
        total_candidates=3,
        explanation="3 evaluated.",
    )
    built = ContextBuilder().build(query, retrieval)
    return query, retrieval, built


def test_query_hashing_hmac_and_privacy_defaults() -> None:
    query, retrieval, built = _sample_retrieval_and_context()

    # Default logger omits raw query and raw memory facts; uses SHA-256 fallback when no secret
    default_logger = AuditLogger()
    default_rec = default_logger.log(query, retrieval, built)  # type: ignore[arg-type]

    assert isinstance(default_rec, AuditLogRecord)
    assert default_rec.query_preview is None
    assert default_rec.query_hash_algorithm == "sha256"
    assert default_rec.query_hash == hashlib.sha256(query.encode("utf-8")).hexdigest()
    assert default_rec.query_char_length == len(query)
    assert default_rec.query_word_count == len(query.split())
    assert default_rec.persisted is False
    assert "No audit store configured" in (default_rec.persistence_error or "")

    # Raw query and raw memory facts must NEVER appear in serialized audit payload
    dumped_json = default_rec.model_dump_json()
    assert "Alice" not in dumped_json
    assert "SECRET_FACT_ANGULAR_PROJECT" not in dumped_json
    assert "SECRET_FACT_TEAM_LEAD" not in dumped_json
    assert "SECRET_FACT_MICROBIOLOGY" not in dumped_json

    # HMAC-SHA256 with configurable secret
    secret = "tp-mle-test-secret"
    hmac_logger = AuditLogger(hmac_secret=secret)
    hmac_rec = hmac_logger.log(query, retrieval, built)  # type: ignore[arg-type]
    expected_hmac = hmac.new(
        secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    assert hmac_rec.query_hash_algorithm == "hmac-sha256"
    assert hmac_rec.query_hash == expected_hmac
    assert hmac_rec.query_hash != default_rec.query_hash

    with pytest.raises(ValueError):
        AuditLogger(hmac_secret="")


def test_sqlite_audit_persistence_and_retrieval_separate_from_memories(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "tp_mle.db"
    memory_store = SQLiteMemoryStore(db_path)
    audit_store = SQLiteAuditStore(db_path)

    query, retrieval, built = _sample_retrieval_and_context()
    logger = AuditLogger(store=audit_store, hmac_secret="academic-secret")

    saved = logger.log(
        query,
        retrieval,
        built,  # type: ignore[arg-type]
        config_snapshot={"risk_level": 0.50, "cost_of_checking": 0.25},
    )

    assert saved.persisted is True
    assert saved.persistence_error is None
    assert saved.retrieved_memory_ids == ["m-ng", "m-lead", "m-bio"]
    assert saved.selected_memory_ids == ["m-ng"]
    assert saved.verification_required_ids == ["m-lead"]
    assert saved.blocked_memory_ids == ["m-bio"]
    assert saved.context_included_ids == ["m-ng", "m-lead"]
    assert saved.context_excluded_ids == ["m-bio"]
    assert saved.config_snapshot["risk_level"] == pytest.approx(0.50)
    assert saved.config_snapshot["token_budget"] == 800

    fetched = logger.get_audit_record(saved.audit_id)
    assert fetched is not None
    assert fetched == saved
    assert len(logger.list_recent_records(limit=10)) == 1

    # Verify audit_logs is a separate table and memories table remains untouched
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {"memories", "audit_logs"}.issubset(tables)
    assert memory_store.list_active_memories() == []


def test_optional_jsonl_audit_store(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "logs" / "audit.jsonl"
    jsonl_store = JsonlAuditStore(jsonl_path)
    query, retrieval, built = _sample_retrieval_and_context()

    logger = AuditLogger(store=jsonl_store, hmac_secret="s1")
    rec = logger.log(query, retrieval, built)  # type: ignore[arg-type]

    assert rec.persisted is True
    assert jsonl_path.exists()
    assert jsonl_store.get_by_id(rec.audit_id) == rec
    assert len(jsonl_store.list_recent(limit=5)) == 1


def test_audit_persistence_failure_handled_gracefully_without_corrupting_memories(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "safe.db"
    memory_store = SQLiteMemoryStore(db_path)
    mem = Memory(
        memory_id="mem-safe",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        source="user",
        source_trust=0.90,
        confidence=0.90,
    )
    memory_store.insert_memory(mem)

    class _FailingAuditStore(BaseAuditStore):
        def save(self, record: AuditLogRecord) -> None:
            raise OSError("Simulated disk full error")

        def get_by_id(self, audit_id: str) -> AuditLogRecord | None:
            return None

        def list_recent(self, limit: int = 50) -> list[AuditLogRecord]:
            return []

    query, retrieval, built = _sample_retrieval_and_context()

    resilient_logger = AuditLogger(
        store=_FailingAuditStore(), raise_on_store_error=False
    )
    rec = resilient_logger.log(query, retrieval, built)  # type: ignore[arg-type]
    assert rec.persisted is False
    assert "OSError: Simulated disk full error" in (rec.persistence_error or "")

    strict_logger = AuditLogger(
        store=_FailingAuditStore(), raise_on_store_error=True
    )
    with pytest.raises(OSError, match="Simulated disk full error"):
        strict_logger.log(query, retrieval, built)  # type: ignore[arg-type]

    # Memory record must remain untouched
    assert memory_store.get_memory_by_id("mem-safe") == mem


def test_audit_logger_handles_empty_or_none_retrieval_and_end_to_end_pipeline(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "e2e.db"
    memory_store = SQLiteMemoryStore(db_path)
    audit_store = SQLiteAuditStore(db_path)

    # Empty / None retrieval logged cleanly
    logger = AuditLogger(store=audit_store, hmac_secret="secret-key")
    empty_built = ContextBuilder().build("Anything", None)
    empty_rec = logger.log("Anything", None, empty_built)
    assert empty_rec.persisted is True
    assert empty_rec.total_candidates == 0
    assert empty_rec.memory_traces == []

    # End-to-end Modules 1 + 5 + 6 + 7 without mutating existing memory records
    class _MockEmb(BaseEmbeddingBackend):
        def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
            vecs: list[list[float]] = []
            for t in texts:
                s = t.lower()
                v = [
                    1.0 if any(k in s for k in ("angular", "component", "frontend")) else 0.0,
                    1.0 if "microbiology" in s else 0.0,
                ]
                norm = float(np.linalg.norm(v)) or 1.0
                vecs.append([x / norm for x in v])
            return vecs

    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    m_ng = Memory(
        memory_id="m-ng",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        source="user",
        source_trust=0.90,
        confidence=0.90,
        timestamp=t0,
    )
    m_bio = Memory(
        memory_id="m-bio",
        fact="User studies microbiology.",
        slot_key="general.fact",
        domain="personal",
        source="user",
        source_trust=0.90,
        confidence=0.95,
        timestamp=t0,
    )
    memory_store.insert_memory(m_ng)
    memory_store.insert_memory(m_bio)

    vector_store = ChromaVectorStore(
        embedding_backend=_MockEmb(),
        collection_name=f"e2e_{uuid.uuid4().hex}",
    )
    vector_store.upsert_memories([m_ng, m_bio])

    retriever = HybridRetriever(store=memory_store, vector_store=vector_store)
    retrieval_res = retriever.retrieve(
        RetrievalQuery(
            query="Help me write an Angular component.",
            task_domain="engineering",
            current_time=t0,
        )
    )
    built_ctx = ContextBuilder().build("Help me write an Angular component.", retrieval_res)
    audit_rec = logger.log("Help me write an Angular component.", retrieval_res, built_ctx)

    assert [e.memory_id for e in built_ctx.included_confirmed] == ["m-ng"]
    assert "microbiology" not in built_ctx.context_text
    assert audit_rec.persisted is True
    assert audit_rec.context_included_ids == ["m-ng"]
    assert audit_rec.blocked_memory_ids == ["m-bio"]

    # Stored memories unchanged
    assert memory_store.get_memory_by_id("m-ng") == m_ng
    assert memory_store.get_memory_by_id("m-bio") == m_bio
