"""Phase 3.3 unit and integration tests: canonical slot linking, negation,
slot cardinality, structured embeddings, polysemy detection, and migrations.
"""

from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid

import pytest

from tp_mle.contradiction.detector import ContradictionDetector
from tp_mle.contradiction.nli_backend import BaseNLIBackend
from tp_mle.contradiction.schemas import NLIPrediction, NLIRelation, NLIScores
from tp_mle.contradiction.slot_policy import SlotCardinality, SlotPolicyRegistry
from tp_mle.engine import LifecycleEngine
from tp_mle.extraction.fact_extractor import FactExtractor
from tp_mle.extraction.semantics import (
    canonicalize_entity,
    detect_polysemous_senses,
    extract_entity_mentions,
)
from tp_mle.lifecycle.schemas import MemoryUpdateAction
from tp_mle.models.schemas import Memory, MemoryPolarity, MemoryStatus
from tp_mle.retrieval.hybrid_retriever import HybridRetriever
from tp_mle.retrieval.schemas import RetrievalQuery
from tp_mle.retrieval.task_gate import TaskRelevanceGate
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import (
    BaseEmbeddingBackend,
    ChromaVectorStore,
    StructuredEmbeddingFormatter,
)


class _RuleMockNLI(BaseNLIBackend):
    """Deterministic NLI stub verifying raw fact pairs are passed."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def predict(self, premise: str, hypothesis: str) -> NLIPrediction:
        self.calls.append((premise, hypothesis))
        p = premise.lower()
        h = hypothesis.lower()

        if (
            ("uses react" in p and "not use react" in h)
            or ("not use react" in p and "uses react" in h)
            or ("prefer java" in p and "do not prefer java" in h)
            or ("uses mongodb" in p and "stopped using mongodb" in h)
            or ("uses fastapi" in p and "django" in h)
        ):
            return NLIPrediction(
                relation=NLIRelation.CONTRADICTION,
                scores=NLIScores(entailment=0.01, contradiction=0.98, neutral=0.01),
            )
        if "uses angular" in p and "not use react" in h:
            return NLIPrediction(
                relation=NLIRelation.ENTAILMENT,
                scores=NLIScores(entailment=0.80, contradiction=0.02, neutral=0.18),
            )
        return NLIPrediction(
            relation=NLIRelation.NEUTRAL,
            scores=NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90),
        )


class _StructuredSpyEmbedding(BaseEmbeddingBackend):
    """Records exact formatted texts passed for embedding while separating topics."""

    def __init__(self) -> None:
        self.recorded_inputs: list[str] = []

    def _vec(self, text: str) -> list[float]:
        lower = text.lower()
        v = [0.0, 0.0, 0.0, 0.0]
        if any(k in lower for k in ("navbar", "layout", "frontend", "ui framework", "next.js")):
            v[0] = 1.0
        if any(k in lower for k in ("backend", "api", "rest", "middleware", "fastapi", "django")):
            v[1] = 1.0
        if any(k in lower for k in ("database", "sql", "postgresql", "mongodb", "sqlite")):
            v[2] = 1.0
        if any(k in lower for k in ("rust", "garden", "gate")):
            v[3] = 1.0
        norm = sum(x * x for x in v) ** 0.5
        if norm == 0.0:
            return [0.0, 0.0, 0.0, 0.0, 1.0]
        return [x / norm for x in v] + [0.0]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.recorded_inputs.extend(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


def test_canonical_slot_linking_aliases_and_cessation_extraction() -> None:
    assert canonicalize_entity("ReactJS") == "react"
    assert canonicalize_entity("Postgres") == "postgresql"
    assert canonicalize_entity("Golang") == "go"
    assert canonicalize_entity("Mongo") == "mongodb"

    extractor = FactExtractor()

    neg_react = extractor.extract_memories("Our application does not use React.", source="user")
    assert len(neg_react) == 1
    assert neg_react[0].slot_key == "general.fact"
    assert neg_react[0].domain == "general"
    assert neg_react[0].polarity == MemoryPolarity.NEGATIVE
    assert neg_react[0].canonical_slot_key == "project.frontend_framework"
    assert neg_react[0].canonical_domain == "engineering"
    assert neg_react[0].entity_mentions == ["react"]

    stopped_mongo = extractor.extract_memories("We stopped using MongoDB.", source="user")
    assert len(stopped_mongo) == 1
    assert stopped_mongo[0].slot_key == "general.fact"
    assert stopped_mongo[0].domain == "general"
    assert stopped_mongo[0].polarity == MemoryPolarity.NEGATIVE
    assert stopped_mongo[0].canonical_slot_key == "project.database"
    assert stopped_mongo[0].entity_mentions == ["mongodb"]

    # Non-negated phrase containing 'non-' must stay POSITIVE
    non_blocking = extractor.extract_memories("Our backend uses non-blocking IO.", source="user")
    assert len(non_blocking) == 1
    assert non_blocking[0].polarity == MemoryPolarity.POSITIVE

    # "My preferred language is Kotlin." maps cleanly
    pref_kotlin = extractor.extract_memories("My preferred language is Kotlin.", source="user")
    assert len(pref_kotlin) == 1
    assert pref_kotlin[0].slot_key == "user.preferred_language"
    assert pref_kotlin[0].entity_mentions == ["kotlin"]


def test_positive_and_negative_react_contradiction_and_negative_react_vs_angular(
    tmp_path: Path,
) -> None:
    # 1. Positive React followed by negative React triggers contradiction & verification blocking
    store = SQLiteMemoryStore(tmp_path / "react.db")
    nli = _RuleMockNLI()
    engine = LifecycleEngine(
        store=store,
        vector_store=ChromaVectorStore(
            embedding_backend=_StructuredSpyEmbedding(),
            collection_name=f"react_{uuid.uuid4().hex}",
        ),
        nli_backend=nli,
    )

    engine.ingest("Our app uses React.", source="user")
    res_neg = engine.ingest("Our application does not use React.", source="user")
    assert res_neg.outcomes[0].action == MemoryUpdateAction.CONFLICT_CONFIDENCE_UPDATED
    assert len(store.list_unresolved_conflicts()) == 1

    # Verify NLI received raw facts, not formatted strings
    assert ("Our app uses React.", "Our application does not use React.") in nli.calls

    # Conflicted React must not enter Confirmed Context
    ctx = engine.retrieve_context("Build a React widget.", task_domain="engineering")
    assert ctx.built_context.included_confirmed == []
    assert any(
        e.fact == "Our app uses React." for e in ctx.built_context.included_unverified
    )

    # 2. Negative React + Positive Angular -> disjoint entities do NOT contradict
    store2 = SQLiteMemoryStore(tmp_path / "ang.db")
    nli2 = _RuleMockNLI()
    engine2 = LifecycleEngine(
        store=store2,
        vector_store=ChromaVectorStore(
            embedding_backend=_StructuredSpyEmbedding(),
            collection_name=f"ang_{uuid.uuid4().hex}",
        ),
        nli_backend=nli2,
    )
    engine2.ingest("Our application does not use React.", source="user")
    res_ang = engine2.ingest("Our app uses Angular.", source="user")
    assert res_ang.outcomes[0].action == MemoryUpdateAction.INSERTED_ACTIVE
    assert store2.list_unresolved_conflicts() == []
    assert nli2.calls == []  # Skipped because disjoint entities on positive vs negative


def test_stopped_using_mongodb_and_exclusive_backend_slot(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "db.db")
    nli = _RuleMockNLI()
    engine = LifecycleEngine(
        store=store,
        vector_store=ChromaVectorStore(
            embedding_backend=_StructuredSpyEmbedding(),
            collection_name=f"db_{uuid.uuid4().hex}",
        ),
        nli_backend=nli,
    )

    # Stopped-using MongoDB challenges MongoDB without affecting PostgreSQL
    engine.ingest("Our database uses MongoDB.", source="user")
    engine.ingest("Our database uses PostgreSQL.", source="tool")
    # Wait: PostgreSQL vs MongoDB in EXCLUSIVE slot went through NLI (_RuleMockNLI returned neutral)
    res_stop = engine.ingest("We stopped using MongoDB.", source="user")
    assert res_stop.outcomes[0].action == MemoryUpdateAction.CONFLICT_CONFIDENCE_UPDATED

    # FastAPI vs Django in EXCLUSIVE backend slot -> corroborated superseding
    engine.ingest("Our backend uses FastAPI.", source="user")
    r_switch = engine.ingest("We switched to Django.", source="user")
    assert r_switch.outcomes[0].action == MemoryUpdateAction.CONFLICT_CONFIDENCE_UPDATED
    r_tool = engine.ingest("Our backend uses Django.", source="tool")
    assert r_tool.outcomes[0].action == MemoryUpdateAction.EXISTING_SUPERSEDED

    active_facts = {m.fact for m in store.list_active_memories()}
    assert "Our backend uses FastAPI." not in active_facts
    assert "Our backend uses Django." in active_facts


def test_slot_cardinality_registry_and_java_kotlin_coexistence(tmp_path: Path) -> None:
    registry = SlotPolicyRegistry()
    assert registry.get_cardinality("project.frontend_framework") == SlotCardinality.EXCLUSIVE
    assert registry.get_cardinality("user.preferred_language") == SlotCardinality.COEXISTING
    # Critical safeguard: unknown/unregistered slots MUST default to COEXISTING
    assert registry.get_cardinality("custom.unregistered_slot") == SlotCardinality.COEXISTING

    store = SQLiteMemoryStore(tmp_path / "langs.db")
    nli = _RuleMockNLI()
    engine = LifecycleEngine(store=store, nli_backend=nli)

    engine.ingest("I prefer Java.", source="user")
    res_kotlin = engine.ingest("I prefer Kotlin.", source="user")
    # Coexisting positive entities skip needless NLI contradiction checks
    assert res_kotlin.outcomes[0].action == MemoryUpdateAction.INSERTED_ACTIVE
    assert nli.calls == []
    assert store.list_unresolved_conflicts() == []

    # Negative Java preference targets ONLY Java, leaving Kotlin completely untouched
    res_no_java = engine.ingest("I do not prefer Java.", source="user")
    assert res_no_java.outcomes[0].action == MemoryUpdateAction.CONFLICT_CONFIDENCE_UPDATED
    assert len(nli.calls) == 1
    assert nli.calls[0] == ("I prefer Java.", "I do not prefer Java.")

    all_active = {m.fact: m for m in store.list_active_memories()}
    assert all_active["I prefer Kotlin."].confidence == pytest.approx(0.90)
    assert all_active["I prefer Kotlin."].verification_required is False
    assert all_active["I prefer Java."].verification_required is True

    # Explicit exclusivity cue overrides COEXISTING default
    kotlin_mem = all_active["I prefer Kotlin."]
    exclusivity_mem = FactExtractor().extract_memories(
        "I exclusively prefer Python instead of Kotlin.", source="user"
    )[0]
    assert registry.should_compare(kotlin_mem, exclusivity_mem) is True


def test_polysemous_sense_detection_across_languages_and_gate_safeguards() -> None:
    # Rust: coding vs ordinary rust
    assert "tech:rust" in detect_polysemous_senses("Write a Rust memory-safe parser.")
    assert "non_tech:rust" in detect_polysemous_senses(
        "Rainwater caused rust on our old garden gate."
    )
    assert (
        extract_entity_mentions("Rainwater caused rust on our old garden gate.") == []
    )

    # Go: coding vs going to store
    assert "tech:go" in detect_polysemous_senses("Build a Go microservice endpoint.")
    assert "non_tech:go" in detect_polysemous_senses("I need to go to the grocery store.")

    # Swift: coding vs Taylor Swift / swift wind
    assert "tech:swift" in detect_polysemous_senses("Build an iOS Swift app.")
    assert "non_tech:swift" in detect_polysemous_senses("A swift wind blew across the lake.")

    # Python: coding vs snake
    assert "tech:python" in detect_polysemous_senses("Write a Python API script.")
    assert "non_tech:python" in detect_polysemous_senses("I saw a huge python snake at the zoo.")

    # Java: coding vs coffee
    assert "tech:java" in detect_polysemous_senses("Compile our Java JVM service.")
    assert "non_tech:java" in detect_polysemous_senses("I drank fresh java coffee beans.")

    gate = TaskRelevanceGate()
    extractor = FactExtractor()

    # Ordinary rust distractor in general.fact must be blocked (requires 0.55)
    garden_rust = extractor.extract_memories(
        "Rainwater caused rust on our old garden gate.", source="user"
    )[0]
    d_garden = gate.evaluate(
        memory=garden_rust,
        query="Write a Rust memory-safe parser.",
        relevance_score=0.3773,
        effective_confidence=0.90,
        task_domain="engineering",
    )
    assert d_garden.allowed is False
    assert "0.55" in d_garden.reason

    # Uncertain/valid engineering memory in general.fact must NEVER be suppressed
    uncertain_eng = extractor.extract_memories(
        "The Rust borrow checker prevents data races.", source="user"
    )[0]
    assert uncertain_eng.slot_key == "general.fact"
    d_eng = gate.evaluate(
        memory=uncertain_eng,
        query="Write a Rust memory-safe parser.",
        relevance_score=0.38,
        effective_confidence=0.90,
        task_domain="engineering",
    )
    assert d_eng.allowed is True

    # Cross-domain / entity mismatch still preserved
    py_pref = extractor.extract_memories("I prefer Python.", source="user")[0]
    d_mismatch = gate.evaluate(
        memory=py_pref,
        query="Build a Go HTTP service.",
        relevance_score=0.40,
        effective_confidence=0.90,
        task_domain="engineering",
    )
    assert d_mismatch.allowed is False


def test_structured_embedding_formatter_and_chromadb_rebuild(tmp_path: Path) -> None:
    formatter = StructuredEmbeddingFormatter()
    fe_mem = FactExtractor().extract_memories("Our app uses Next.js.", source="user")[0]
    be_mem = FactExtractor().extract_memories("Our backend uses Express.", source="tool")[0]
    gen_mem = FactExtractor().extract_memories("I enjoy astronomy books.", source="user")[0]

    fe_formatted = formatter.format(fe_mem)
    be_formatted = formatter.format(be_mem)
    assert fe_formatted.startswith("Our app uses Next.js.")
    assert "navbar" in fe_formatted or "layout" in fe_formatted
    assert be_formatted.startswith("Our backend uses Express.")
    assert "middleware" in be_formatted or "REST" in be_formatted
    assert "navbar" not in be_formatted  # Distinct frontend vs backend descriptors
    assert formatter.format(gen_mem) == "I enjoy astronomy books."  # general.fact unenriched

    store = SQLiteMemoryStore(tmp_path / "rebuild.db")
    store.insert_memory(fe_mem)
    store.insert_memory(be_mem)
    store.insert_memory(gen_mem)

    spy = _StructuredSpyEmbedding()
    v2_chroma = ChromaVectorStore(
        embedding_backend=spy,
        collection_name="tp_mle_memories_minilm_384_v2_test",
        persist_directory=tmp_path / "chroma",
        embedding_formatter=formatter,
    )
    stats = v2_chroma.sync_from_store(store)
    assert stats == {"upserted": 3, "deleted": 0}
    assert any("navbar" in txt for txt in spy.recorded_inputs)
    assert "I enjoy astronomy books." in spy.recorded_inputs

    # Raw ChromaDB document and retrieved Memory.fact stay untouched
    raw_docs = v2_chroma._collection.get(ids=[fe_mem.memory_id], include=["documents"])
    assert raw_docs["documents"] == ["Our app uses Next.js."]

    retriever = HybridRetriever(store=store, vector_store=v2_chroma)
    res = retriever.retrieve(
        RetrievalQuery(query="Build a responsive navbar layout.", task_domain="engineering")
    )
    assert [i.memory.memory_id for i in res.selected_memories] == [fe_mem.memory_id]
    assert res.selected_memories[0].memory.fact == "Our app uses Next.js."


def test_legacy_sqlite_migration_adds_phase3_3_columns_safely(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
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
            status TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO memories (memory_id, fact, slot_key, domain, source, source_trust, confidence, timestamp, status)
        VALUES ('leg-1', 'Our app uses Angular.', 'project.frontend_framework', 'engineering', 'user', 0.9, 0.9, '2026-01-01T00:00:00+00:00', 'active')
        """
    )
    conn.commit()
    conn.close()

    migrated = SQLiteMemoryStore(db_path)
    loaded = migrated.get_memory_by_id("leg-1")
    assert loaded is not None
    assert loaded.fact == "Our app uses Angular."
    assert loaded.polarity == MemoryPolarity.POSITIVE
    assert loaded.canonical_slot_key is None
    assert loaded.entity_mentions == []
    assert loaded.sense_tags == []

    # New Phase 3.3 memory also inserts and reads cleanly
    neg = FactExtractor().extract_memories("Our application does not use React.", source="user")[0]
    migrated.insert_memory(neg)
    fetched = migrated.get_memory_by_id(neg.memory_id)
    assert fetched is not None
    assert fetched.polarity == MemoryPolarity.NEGATIVE
    assert fetched.canonical_slot_key == "project.frontend_framework"
    assert fetched.entity_mentions == ["react"]


def test_free_form_chat_facts_do_not_cross_check_in_coexisting_slot() -> None:
    """Regression (LongMemEval): entity-less chat sentences in general.fact must not
    be sent to NLI against each other, and a bare "No, I don't think so." must not
    challenge every stored fact."""
    policy = SlotPolicyRegistry()
    ts = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def mem(fact: str, polarity: MemoryPolarity = MemoryPolarity.POSITIVE) -> Memory:
        return Memory(fact=fact, slot_key="general.fact", domain="general", source="user",
                      source_trust=0.9, confidence=0.9, timestamp=ts, polarity=polarity)

    boots = mem("I'm trying to decide between two hiking boots for my upcoming trip.")
    sneakers = mem("I just got a new pair of sneakers last weekend.")
    bare_no = mem("No, I don't think so.", MemoryPolarity.NEGATIVE)
    assert policy.should_compare(boots, sneakers) is False
    assert policy.should_compare(boots, bare_no) is False
    # Same-slot exclusive claims are still compared.
    react = Memory(fact="Our app uses React.", slot_key="project.frontend_framework",
                   domain="engineering", source="user", source_trust=0.9, confidence=0.9, timestamp=ts)
    angular = react.model_copy(update={"memory_id": "x", "fact": "We moved to Angular."})
    assert policy.should_compare(react, angular) is True
