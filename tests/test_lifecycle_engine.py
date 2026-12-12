"""Deterministic integration and unit tests for Module 8: LifecycleEngine."""

from collections.abc import Sequence
from contextlib import closing
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
from pathlib import Path
import sqlite3
import uuid

import numpy as np
import pytest

from tp_mle.contradiction.nli_backend import BaseNLIBackend
from tp_mle.contradiction.schemas import NLIPrediction, NLIRelation, NLIScores
from tp_mle.engine import LifecycleEngine
from tp_mle.lifecycle import LifecycleAuditLogger, MemoryUpdateAction, SQLiteLifecycleAuditStore
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import BaseEmbeddingBackend, ChromaVectorStore


class _MockEmbeddingBackend(BaseEmbeddingBackend):
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            s = text.lower()
            v = [
                1.0 if any(k in s for k in ("react", "angular", "vue", "frontend", "component")) else 0.0,
                1.0 if any(k in s for k in ("python", "fastapi", "backend")) else 0.0,
                1.0 if any(k in s for k in ("arjun", "team lead")) else 0.0,
                1.0 if "microbiology" in s else 0.0,
            ]
            norm = float(np.linalg.norm(v)) or 1.0
            vectors.append([x / norm for x in v])
        return vectors


class _RuleMockNLIBackend(BaseNLIBackend):
    """Deterministic NLI stub supporting React/Angular/Vue, entailment, and neutral."""

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        p = premise.lower()
        h = hypothesis.lower()

        # Contradictions between competing frontend frameworks
        frameworks = ("react", "angular", "vue")
        p_fw = next((fw for fw in frameworks if fw in p), None)
        h_fw = next((fw for fw in frameworks if fw in h), None)
        if p_fw and h_fw and p_fw != h_fw:
            return NLIPrediction(
                relation=NLIRelation.CONTRADICTION,
                scores=NLIScores(entailment=0.03, contradiction=0.92, neutral=0.05),
            )

        if p.strip().rstrip(".!") == h.strip().rstrip(".!"):
            return NLIPrediction(
                relation=NLIRelation.ENTAILMENT,
                scores=NLIScores(entailment=0.94, contradiction=0.02, neutral=0.04),
            )

        return NLIPrediction(
            relation=NLIRelation.NEUTRAL,
            scores=NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90),
        )


def _build_engine(
    tmp_path: Path,
    *,
    hmac_secret: str | None = "test-hmac-secret",
    raise_on_vector_error: bool = False,
) -> tuple[LifecycleEngine, SQLiteMemoryStore, ChromaVectorStore, SQLiteLifecycleAuditStore]:
    db_path = tmp_path / "engine_test.db"
    store = SQLiteMemoryStore(db_path)
    vector_store = ChromaVectorStore(
        embedding_backend=_MockEmbeddingBackend(),
        collection_name=f"engine_{uuid.uuid4().hex}",
    )
    lifecycle_audit_store = SQLiteLifecycleAuditStore(db_path)
    lifecycle_audit_logger = LifecycleAuditLogger(
        store=lifecycle_audit_store,
        hmac_secret=hmac_secret,
    )
    engine = LifecycleEngine(
        store=store,
        vector_store=vector_store,
        nli_backend=_RuleMockNLIBackend(),
        lifecycle_audit_logger=lifecycle_audit_logger,
        hmac_secret=hmac_secret,
        raise_on_vector_error=raise_on_vector_error,
    )
    return engine, store, vector_store, lifecycle_audit_store


def test_ingest_new_memory_and_retrieve_context(tmp_path: Path) -> None:
    engine, store, vector_store, audit_store = _build_engine(tmp_path)
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    ingest_res = engine.ingest("Our app uses Angular.", source="user", timestamp=t0)

    assert ingest_res.extracted_count == 1
    assert ingest_res.vector_synced is True
    assert ingest_res.outcomes[0].action == MemoryUpdateAction.INSERTED_ACTIVE
    assert ingest_res.audit_record.persisted is True

    mem = ingest_res.outcomes[0].new_memory
    assert store.get_memory_by_id(mem.memory_id) == mem
    assert vector_store.count() == 1
    assert audit_store.get_by_id(ingest_res.audit_record.audit_id) == ingest_res.audit_record

    ret = engine.retrieve_context(
        "Help me write an Angular component.",
        task_domain="engineering",
        current_time=t0,
    )
    assert [e.memory_id for e in ret.built_context.included_confirmed] == [mem.memory_id]
    assert ret.built_context.included_unverified == []
    assert ret.audit_record.persisted is True


def test_react_to_angular_conflict_persists_verification_and_blocks_confirmed_context(
    tmp_path: Path,
) -> None:
    engine, store, _, _ = _build_engine(tmp_path)
    t_jan = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    t_mar = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    res_react = engine.ingest("Our app uses React.", source="user", timestamp=t_jan)
    react_id = res_react.outcomes[0].new_memory.memory_id

    res_angular = engine.ingest("We moved to Angular.", source="user", timestamp=t_mar)
    outcome = res_angular.outcomes[0]
    angular_id = outcome.new_memory.memory_id

    assert outcome.action == MemoryUpdateAction.CONFLICT_CONFIDENCE_UPDATED
    assert len(outcome.created_conflicts) == 1
    assert outcome.superseded_memory_ids == []

    react_mem = store.get_memory_by_id(react_id)
    angular_mem = store.get_memory_by_id(angular_id)
    assert react_mem is not None and angular_mem is not None
    assert react_mem.status == MemoryStatus.ACTIVE
    assert react_mem.confidence == pytest.approx(0.54383169, abs=1e-6)
    assert react_mem.verification_required is True
    assert angular_mem.status == MemoryStatus.ACTIVE
    assert angular_mem.confidence == pytest.approx(0.90)
    assert angular_mem.verification_required is True

    # Subsequent retrieval must NOT let either conflicted memory enter Confirmed Context
    ret = engine.retrieve_context(
        "Help me write a frontend component.",
        task_domain="engineering",
        current_time=t_mar,
    )
    assert ret.retrieval_result.selected_memories == []
    assert ret.built_context.included_confirmed == []
    assert {e.memory_id for e in ret.built_context.included_unverified} == {
        react_id,
        angular_id,
    }


def test_explicit_resolve_conflict_confirms_winner_with_bounded_boost_and_supersedes_loser(
    tmp_path: Path,
) -> None:
    engine, store, vector_store, _ = _build_engine(tmp_path)
    t_jan = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    t_mar = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    t_confirm = datetime(2026, 3, 2, 12, 0, tzinfo=timezone.utc)

    react_id = engine.ingest("Our app uses React.", source="user", timestamp=t_jan).outcomes[0].new_memory.memory_id
    ang_res = engine.ingest("We moved to Angular.", source="user", timestamp=t_mar)
    angular_id = ang_res.outcomes[0].new_memory.memory_id
    conflict_id = ang_res.outcomes[0].created_conflicts[0].conflict_id

    resolved = engine.resolve_conflict(
        conflict_id, angular_id, source="user", resolved_at=t_confirm
    )

    # Symmetric log-odds confirmation with s=0.50, r=0.90: O_prior=9 -> O_post=27 -> 27/28=0.9642857 (< 0.98)
    expected_conf = 27.0 / 28.0
    assert resolved.previous_winning_confidence == pytest.approx(0.90)
    assert resolved.updated_winning_confidence == pytest.approx(expected_conf, abs=1e-9)
    assert resolved.updated_winning_confidence < 1.0
    assert resolved.winning_memory.verification_required is False
    assert resolved.winning_memory.timestamp == t_mar
    assert resolved.winning_memory.last_verified_at == t_confirm
    assert resolved.superseded_memory is not None
    assert resolved.superseded_memory.status == MemoryStatus.SUPERSEDED
    assert resolved.superseded_memory.verification_required is False
    assert resolved.vector_synced is True
    assert resolved.audit_record.persisted is True

    # Conflict marked resolved; React preserved in SQLite as SUPERSEDED
    assert engine.get_unresolved_conflicts() == []
    persisted_react = store.get_memory_by_id(react_id)
    assert persisted_react is not None and persisted_react.status == MemoryStatus.SUPERSEDED

    # ChromaDB excludes SUPERSEDED React; retrieval now places Angular in Confirmed Context
    assert [h.memory_id for h in vector_store.search("frontend React Angular")] == [
        angular_id
    ]
    ret = engine.retrieve_context(
        "Help me write a frontend component.",
        task_domain="engineering",
        current_time=t_confirm,
    )
    assert [e.memory_id for e in ret.built_context.included_confirmed] == [angular_id]
    assert ret.built_context.included_unverified == []


def test_conflict_scoped_resolution_does_not_resolve_unrelated_conflicts(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "multi_conflict.db"
    store = SQLiteMemoryStore(db_path)
    vector_store = ChromaVectorStore(
        embedding_backend=_MockEmbeddingBackend(),
        collection_name=f"multi_{uuid.uuid4().hex}",
    )
    from tp_mle.invalidation import BayesianUpdater

    engine = LifecycleEngine(
        store=store,
        vector_store=vector_store,
        nli_backend=_RuleMockNLIBackend(),
        # Lower threshold so Angular stays ACTIVE across two simultaneous user contradictions
        bayesian_updater=BayesianUpdater(superseding_threshold=0.10),
        lifecycle_audit_logger=LifecycleAuditLogger(
            store=SQLiteLifecycleAuditStore(db_path)
        ),
    )
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    m_ang = engine.ingest("Our app uses Angular.", source="tool", timestamp=t0).outcomes[0].new_memory.memory_id

    res_react = engine.ingest("We moved to React.", source="user", timestamp=t0)
    m_react = res_react.outcomes[0].new_memory.memory_id
    c_ang_react = res_react.outcomes[0].created_conflicts[0].conflict_id

    res_vue = engine.ingest("We switched to Vue.", source="user", timestamp=t0)
    m_vue = res_vue.outcomes[0].new_memory.memory_id
    vue_conflicts = {
        (c.existing_memory_id, c.new_memory_id): c.conflict_id
        for c in res_vue.outcomes[0].created_conflicts
    }
    c_ang_vue = vue_conflicts[(m_ang, m_vue)]
    c_react_vue = vue_conflicts[(m_react, m_vue)]

    # confirm_memory must REFUSE to silently resolve multiple unresolved conflicts
    with pytest.raises(ValueError, match="resolve_conflict"):
        engine.confirm_memory(m_ang)

    # Resolve ONLY c_ang_react in favor of Angular; c_ang_vue must stay unresolved!
    res1 = engine.resolve_conflict(c_ang_react, m_ang, source="user", resolved_at=t0)
    assert res1.winning_memory.verification_required is True  # still conflicted with Vue!
    assert store.get_conflict_by_id(c_ang_vue).status == "unresolved"  # type: ignore[union-attr]
    react_after = store.get_memory_by_id(m_react)
    assert react_after is not None
    assert react_after.status == MemoryStatus.SUPERSEDED
    assert react_after.verification_required is True  # c_react_vue still unresolved

    # Invalid winning memory for a conflict must raise ValueError
    with pytest.raises(ValueError):
        engine.resolve_conflict(c_ang_vue, m_react)

    # Resolve c_ang_vue in favor of Angular -> Angular now has 0 unresolved conflicts!
    res2 = engine.resolve_conflict(c_ang_vue, m_ang, source="user", resolved_at=t0)
    assert res2.winning_memory.verification_required is False
    assert engine.get_unresolved_conflicts(memory_id=m_ang) == []
    assert store.get_conflict_by_id(c_react_vue).status == "unresolved"  # type: ignore[union-attr]


def test_refute_memory_and_refresh_verification_semantics(tmp_path: Path) -> None:
    engine, store, _, _ = _build_engine(tmp_path)
    t_old = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    t_now = t_old + timedelta(days=200)

    # Non-conflicted memory staleness refresh preserves timestamp and confidence
    lead_id = engine.ingest("My team lead is Arjun.", source="user", timestamp=t_old).outcomes[0].new_memory.memory_id
    refreshed = engine.refresh_verification(lead_id, verified_at=t_now)
    assert refreshed.timestamp == t_old
    assert refreshed.last_verified_at == t_now
    assert refreshed.confidence == pytest.approx(0.90)

    # Conflicted memory cannot bypass resolve_conflict via refresh_verification
    react_id = engine.ingest("Our app uses React.", source="user", timestamp=t_now).outcomes[0].new_memory.memory_id
    ang_res = engine.ingest("We moved to Angular.", source="user", timestamp=t_now)
    ang_id = ang_res.outcomes[0].new_memory.memory_id
    with pytest.raises(ValueError, match="resolve_conflict"):
        engine.refresh_verification(react_id)

    # Refuting React supersedes React and clears Angular's verification flag WITHOUT boosting confidence
    refute_audit = engine.refute_memory(react_id, refuted_at=t_now)
    assert refute_audit.persisted is True
    assert store.get_memory_by_id(react_id).status == MemoryStatus.SUPERSEDED  # type: ignore[union-attr]
    surviving_ang = store.get_memory_by_id(ang_id)
    assert surviving_ang is not None
    assert surviving_ang.verification_required is False
    assert surviving_ang.confidence == pytest.approx(0.90)


def test_evidence_deduplication_prevents_compounding_and_allows_independent_sources(
    tmp_path: Path,
) -> None:
    engine, store, _, _ = _build_engine(tmp_path)
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    react_id = engine.ingest("Our app uses React.", source="user", timestamp=t0).outcomes[0].new_memory.memory_id

    # First user contradiction lowers React 0.90 -> 0.5438
    first = engine.ingest("We moved to Angular.", source="user", timestamp=t0)
    ang_id = first.outcomes[0].new_memory.memory_id
    conf_after_first = store.get_memory_by_id(react_id).confidence  # type: ignore[union-attr]
    assert conf_after_first == pytest.approx(0.54383169, abs=1e-6)

    # Repeating identical input from same user source must NOT compound Bayesian update
    repeat_active = engine.ingest("We moved to Angular.", source="user", timestamp=t0)
    assert repeat_active.outcomes[0].action == MemoryUpdateAction.DUPLICATE_IGNORED
    assert store.get_memory_by_id(react_id).confidence == pytest.approx(conf_after_first)  # type: ignore[union-attr]

    # Even if ang_id is refuted so it's no longer ACTIVE, repeating the exact same user fact
    # is caught by applied_contradictions and skipped!
    engine.refute_memory(ang_id)
    repeat_after_refute = engine.ingest("We moved to Angular.", source="user", timestamp=t0)
    assert repeat_after_refute.outcomes[0].action == MemoryUpdateAction.DUPLICATE_CONTRADICTION_SKIPPED
    assert store.get_memory_by_id(react_id).confidence == pytest.approx(conf_after_first)  # type: ignore[union-attr]

    # Independent corroboration from a DIFFERENT source ("tool") applies and pushes React <= 0.30 -> SUPERSEDED!
    tool_corroboration = engine.ingest("We moved to Angular.", source="tool", timestamp=t0)
    assert tool_corroboration.outcomes[0].action == MemoryUpdateAction.EXISTING_SUPERSEDED
    react_final = store.get_memory_by_id(react_id)
    assert react_final is not None
    assert react_final.confidence <= 0.30
    assert react_final.status == MemoryStatus.SUPERSEDED


def test_low_trust_contradiction_is_suppressed_and_excluded_from_retrieval(
    tmp_path: Path,
) -> None:
    engine, store, vector_store, _ = _build_engine(tmp_path)
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    react_id = engine.ingest("Our app uses React.", source="user", timestamp=t0).outcomes[0].new_memory.memory_id

    guess_res = engine.ingest(
        "Our app uses Angular.", source="agent_inference", timestamp=t0
    )
    outcome = guess_res.outcomes[0]
    assert outcome.action == MemoryUpdateAction.INSERTED_SUPPRESSED
    assert outcome.new_memory.status == MemoryStatus.SUPPRESSED

    # Existing React memory untouched and unconflicted
    react_mem = store.get_memory_by_id(react_id)
    assert react_mem is not None
    assert react_mem.confidence == pytest.approx(0.90)
    assert react_mem.status == MemoryStatus.ACTIVE
    assert react_mem.verification_required is False

    # Suppressed candidate preserved in SQLite, excluded from ChromaDB and retrieval
    assert store.get_memory_by_id(outcome.new_memory.memory_id) is not None
    assert vector_store.count() == 1
    ret = engine.retrieve_context(
        "Frontend uses React or Angular", task_domain="engineering", current_time=t0
    )
    assert [e.memory_id for e in ret.built_context.included_confirmed] == [react_id]


def test_neutral_and_duplicate_reverification(tmp_path: Path) -> None:
    engine, store, _, _ = _build_engine(tmp_path)
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=30)

    r1 = engine.ingest("Our app uses React.", source="user", timestamp=t0)
    react_id = r1.outcomes[0].new_memory.memory_id

    # Neutral statement in same slot coexists without altering React
    r_neutral = engine.ingest("Our frontend repo is well tested.", source="user", timestamp=t0)
    assert r_neutral.outcomes[0].action == MemoryUpdateAction.INSERTED_ACTIVE
    assert store.get_memory_by_id(react_id).confidence == pytest.approx(0.90)  # type: ignore[union-attr]

    # Repeating identical non-conflicted active fact refreshes last_verified_at without duplicate
    r_dup = engine.ingest("Our app uses React.", source="user", timestamp=t1)
    assert r_dup.outcomes[0].action == MemoryUpdateAction.DUPLICATE_REVERIFIED
    refreshed = store.get_memory_by_id(react_id)
    assert refreshed is not None
    assert refreshed.timestamp == t0
    assert refreshed.last_verified_at == t1
    assert len(store.list_active_memories_by_slot_key("project.frontend_framework")) == 2


def test_sqlite_rollback_and_chromadb_failure_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, store, vector_store, _ = _build_engine(tmp_path)
    t0 = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)

    react_id = engine.ingest("Our app uses React.", source="user", timestamp=t0).outcomes[0].new_memory.memory_id

    # 1. Simulate SQLite error inside transaction -> rolls back completely, Chroma unchanged
    original_apply = store.apply_lifecycle_batch

    def _failing_sqlite_batch(**kwargs: object) -> None:
        with store._connection() as conn:
            conn.execute(
                "UPDATE memories SET confidence = 0.01 WHERE memory_id = ?",
                (react_id,),
            )
            raise sqlite3.OperationalError("Simulated SQLite batch failure")

    monkeypatch.setattr(store, "apply_lifecycle_batch", _failing_sqlite_batch)
    with pytest.raises(sqlite3.OperationalError):
        engine.ingest("We moved to Angular.", source="user", timestamp=t0)

    monkeypatch.setattr(store, "apply_lifecycle_batch", original_apply)
    assert store.get_memory_by_id(react_id).confidence == pytest.approx(0.90)  # type: ignore[union-attr]
    assert vector_store.count() == 1

    # 2. Simulate ChromaDB failure after SQLite commit -> SQLite stays committed, sync repairs Chroma
    def _failing_upsert(memories: Sequence[Memory]) -> None:
        raise ConnectionError("Simulated ChromaDB outage")

    monkeypatch.setattr(vector_store, "upsert_memories", _failing_upsert)
    ingest_outage = engine.ingest("We moved to Angular.", source="user", timestamp=t0)
    angular_id = ingest_outage.outcomes[0].new_memory.memory_id

    assert ingest_outage.vector_synced is False
    assert "ConnectionError: Simulated ChromaDB outage" in (
        ingest_outage.vector_sync_error or ""
    )
    # SQLite already persisted Angular and updated React cleanly
    assert store.get_memory_by_id(angular_id) is not None
    assert store.get_memory_by_id(react_id).verification_required is True  # type: ignore[union-attr]
    assert vector_store.count() == 1  # Chroma still lagging before recovery

    # Restore ChromaDB and run sync_vector_store() repair
    monkeypatch.undo()
    sync_stats = engine.sync_vector_store()
    assert sync_stats == {"upserted": 2, "deleted": 0}
    assert set(vector_store.list_ids()) == {react_id, angular_id}


def test_lifecycle_audit_privacy_and_legacy_sqlite_migration(tmp_path: Path) -> None:
    # Verify HMAC-SHA256 privacy (no raw text/facts stored) & SHA-256 fallback
    engine_hmac, _, _, audit_hmac = _build_engine(tmp_path / "hmac", hmac_secret="sec-1")
    secret_input = "Our app uses React for Alice."
    res_hmac = engine_hmac.ingest(secret_input, source="user")
    rec_hmac = audit_hmac.get_by_id(res_hmac.audit_record.audit_id)
    assert rec_hmac is not None
    assert rec_hmac.input_hash_algorithm == "hmac-sha256"
    assert rec_hmac.input_hash == hmac.new(
        b"sec-1", secret_input.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    assert "Alice" not in rec_hmac.model_dump_json()

    engine_plain, _, _, audit_plain = _build_engine(tmp_path / "plain", hmac_secret=None)
    res_plain = engine_plain.ingest(secret_input, source="user")
    rec_plain = audit_plain.get_by_id(res_plain.audit_record.audit_id)
    assert rec_plain is not None
    assert rec_plain.input_hash_algorithm == "sha256"
    assert rec_plain.input_hash == hashlib.sha256(secret_input.encode("utf-8")).hexdigest()
    assert "Alice" not in rec_plain.model_dump_json()

    # Legacy SQLite DB without verification_required column migrates safely
    legacy_db = tmp_path / "legacy_v7.db"
    with closing(sqlite3.connect(legacy_db)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE memories (
                memory_id TEXT PRIMARY KEY,
                fact TEXT NOT NULL,
                slot_key TEXT NOT NULL,
                domain TEXT NOT NULL,
                source TEXT NOT NULL,
                source_trust REAL NOT NULL,
                confidence REAL NOT NULL,
                timestamp TEXT NOT NULL,
                last_verified_at TEXT,
                status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO memories VALUES (
                'old-1', 'Our app uses React.', 'project.frontend_framework',
                'engineering', 'user', 0.9, 0.9, '2026-01-01T00:00:00+00:00', NULL, 'active'
            )
            """
        )

    migrated_store = SQLiteMemoryStore(legacy_db)
    migrated_mem = migrated_store.get_memory_by_id("old-1")
    assert migrated_mem is not None
    assert migrated_mem.verification_required is False
