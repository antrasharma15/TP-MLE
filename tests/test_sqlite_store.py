"""Unit tests for the Memory schema and SQLiteMemoryStore."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import uuid

import pytest
from pydantic import ValidationError

from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore


@pytest.fixture
def store(tmp_path: Path) -> SQLiteMemoryStore:
    """Provide an isolated SQLiteMemoryStore backed by a temporary database."""
    return SQLiteMemoryStore(tmp_path / "test_tp_mle.db")


def _make_memory(
    *,
    memory_id: str | None = None,
    fact: str = "Our web app uses React.",
    slot_key: str = "project.frontend_framework",
    domain: str = "engineering",
    source: str = "user",
    source_trust: float = 0.9,
    confidence: float = 0.9,
    timestamp: datetime | None = None,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> Memory:
    """Create a valid sample Memory record with optional field overrides."""
    return Memory(
        memory_id=memory_id or str(uuid.uuid4()),
        fact=fact,
        slot_key=slot_key,
        domain=domain,
        source=source,
        source_trust=source_trust,
        confidence=confidence,
        timestamp=timestamp or datetime.now(timezone.utc),
        status=status,
    )


def test_memory_status_values() -> None:
    assert MemoryStatus.ACTIVE.value == "active"
    assert MemoryStatus.SUPERSEDED.value == "superseded"
    assert MemoryStatus.SUPPRESSED.value == "suppressed"
    assert [s.value for s in MemoryStatus] == ["active", "superseded", "suppressed"]


def test_memory_model_defaults() -> None:
    memory = Memory(
        fact="Our web app uses React.",
        slot_key="project.frontend_framework",
        source="user",
        source_trust=0.9,
        confidence=0.9,
    )
    assert memory.memory_id
    assert memory.domain == "general"
    assert memory.status == MemoryStatus.ACTIVE
    assert memory.timestamp.tzinfo is not None


@pytest.mark.parametrize("bad_value", [-0.01, -1.0, 1.01, 2.5])
def test_rejects_invalid_confidence_and_source_trust(bad_value: float) -> None:
    with pytest.raises(ValidationError):
        _make_memory(confidence=bad_value)

    with pytest.raises(ValidationError):
        _make_memory(source_trust=bad_value)


def test_database_initialization_creates_file_table_and_indexes(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "sqlite" / "tp_mle.db"
    assert not db_file.exists()

    initialized_store = SQLiteMemoryStore(db_file)
    assert db_file.exists()

    with sqlite3.connect(db_file) as conn:
        objects = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
            ).fetchall()
        }

    assert "memories" in objects
    assert "idx_memories_status" in objects
    assert "idx_memories_slot_key" in objects
    assert "idx_memories_domain" in objects

    # Re-initializing on an existing database should be idempotent.
    sample = _make_memory(memory_id="init-check")
    initialized_store.insert_memory(sample)
    reopened_store = SQLiteMemoryStore(db_file)
    assert reopened_store.get_memory_by_id("init-check") == sample


def test_insert_memory_persists_record(store: SQLiteMemoryStore) -> None:
    memory = _make_memory(memory_id="mem-insert")
    returned = store.insert_memory(memory)

    assert returned == memory
    assert len(store.list_active_memories()) == 1


def test_get_memory_by_id_returns_exact_fields(store: SQLiteMemoryStore) -> None:
    ts = datetime(2026, 1, 15, 10, 30, tzinfo=timezone.utc)
    memory = _make_memory(
        memory_id="mem-001",
        fact="Backend service runs on FastAPI.",
        slot_key="project.backend_framework",
        domain="architecture",
        source="tool",
        source_trust=0.95,
        confidence=0.88,
        timestamp=ts,
        status=MemoryStatus.ACTIVE,
    )
    store.insert_memory(memory)

    fetched = store.get_memory_by_id("mem-001")
    assert fetched is not None
    assert fetched.memory_id == "mem-001"
    assert fetched.fact == "Backend service runs on FastAPI."
    assert fetched.slot_key == "project.backend_framework"
    assert fetched.domain == "architecture"
    assert fetched.source == "tool"
    assert fetched.source_trust == pytest.approx(0.95)
    assert fetched.confidence == pytest.approx(0.88)
    assert fetched.timestamp == ts
    assert fetched.status == MemoryStatus.ACTIVE


def test_get_memory_by_id_returns_none_when_nonexistent(
    store: SQLiteMemoryStore,
) -> None:
    assert store.get_memory_by_id("non-existent-id") is None


def test_list_active_memories_excludes_superseded_and_suppressed(
    store: SQLiteMemoryStore,
) -> None:
    assert store.list_active_memories() == []

    t1 = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(days=10)
    t3 = t1 + timedelta(days=20)
    t4 = t1 + timedelta(days=30)

    old_active = _make_memory(memory_id="m1", fact="Uses Python", timestamp=t1)
    superseded = _make_memory(
        memory_id="m2",
        fact="Uses React",
        timestamp=t2,
        status=MemoryStatus.SUPERSEDED,
    )
    suppressed = _make_memory(
        memory_id="m3",
        fact="Unverified guess",
        timestamp=t3,
        status=MemoryStatus.SUPPRESSED,
    )
    newer_active = _make_memory(memory_id="m4", fact="Uses Angular", timestamp=t4)

    for item in (old_active, superseded, suppressed, newer_active):
        store.insert_memory(item)

    active = store.list_active_memories()
    assert [m.memory_id for m in active] == ["m4", "m1"]


def test_list_active_memories_by_slot_key_filters_slot_and_status(
    store: SQLiteMemoryStore,
) -> None:
    t1 = datetime(2026, 1, 1, 9, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(days=10)
    t3 = t1 + timedelta(days=20)
    t4 = t1 + timedelta(days=30)

    old_frontend = _make_memory(
        memory_id="fe-1",
        fact="Our app uses React.",
        slot_key="project.frontend_framework",
        timestamp=t1,
    )
    superseded_frontend = _make_memory(
        memory_id="fe-sup",
        fact="Our app uses Vue.",
        slot_key="project.frontend_framework",
        timestamp=t2,
        status=MemoryStatus.SUPERSEDED,
    )
    other_slot = _make_memory(
        memory_id="be-1",
        fact="Our backend uses FastAPI.",
        slot_key="project.backend_framework",
        timestamp=t3,
    )
    newer_frontend = _make_memory(
        memory_id="fe-2",
        fact="Our app uses Angular.",
        slot_key="project.frontend_framework",
        timestamp=t4,
    )

    for item in (old_frontend, superseded_frontend, other_slot, newer_frontend):
        store.insert_memory(item)

    frontend_active = store.list_active_memories_by_slot_key(
        "project.frontend_framework"
    )
    assert [m.memory_id for m in frontend_active] == ["fe-2", "fe-1"]
    assert store.list_active_memories_by_slot_key("nonexistent.slot") == []


def test_list_active_memories_filtered_and_batch_get_by_ids(
    store: SQLiteMemoryStore,
) -> None:
    m1 = _make_memory(
        memory_id="m-eng-fe",
        fact="Uses Angular",
        slot_key="project.frontend_framework",
        domain="engineering",
    )
    m2 = _make_memory(
        memory_id="m-eng-be",
        fact="Uses FastAPI",
        slot_key="project.backend_framework",
        domain="engineering",
    )
    m3 = _make_memory(
        memory_id="m-sup",
        fact="Uses React",
        slot_key="project.frontend_framework",
        domain="engineering",
        status=MemoryStatus.SUPERSEDED,
    )
    m4 = _make_memory(
        memory_id="m-pref",
        fact="Likes Python",
        slot_key="user.preferred_language",
        domain="preferences",
    )
    for item in (m1, m2, m3, m4):
        store.insert_memory(item)

    eng_only = store.list_active_memories_filtered(domain="engineering")
    assert {m.memory_id for m in eng_only} == {"m-eng-fe", "m-eng-be"}

    exact = store.list_active_memories_filtered(
        domain="engineering", slot_key="project.frontend_framework"
    )
    assert [m.memory_id for m in exact] == ["m-eng-fe"]

    batch = store.get_memories_by_ids(["m-pref", "missing", "m-eng-fe", "m-pref"])
    assert [m.memory_id for m in batch] == ["m-pref", "m-eng-fe"]
    assert store.get_memories_by_ids([]) == []


def test_update_memory_status_transitions_and_validation(
    store: SQLiteMemoryStore,
) -> None:
    memory = _make_memory(memory_id="mem-status")
    store.insert_memory(memory)

    # Transition ACTIVE -> SUPERSEDED via enum
    assert store.update_memory_status("mem-status", MemoryStatus.SUPERSEDED) is True
    superseded = store.get_memory_by_id("mem-status")
    assert superseded is not None
    assert superseded.status == MemoryStatus.SUPERSEDED
    assert store.list_active_memories() == []

    # Transition SUPERSEDED -> SUPPRESSED via string
    assert store.update_memory_status("mem-status", "suppressed") is True
    suppressed = store.get_memory_by_id("mem-status")
    assert suppressed is not None
    assert suppressed.status == MemoryStatus.SUPPRESSED
    assert store.list_active_memories() == []

    # Nonexistent ID returns False
    assert store.update_memory_status("missing-id", MemoryStatus.ACTIVE) is False

    # Invalid status raises ValueError
    with pytest.raises(ValueError):
        store.update_memory_status("mem-status", "archived")


def test_duplicate_memory_id_raises_integrity_error(store: SQLiteMemoryStore) -> None:
    original = _make_memory(memory_id="dup-1", fact="Original fact")
    duplicate = _make_memory(memory_id="dup-1", fact="Conflicting duplicate")

    store.insert_memory(original)

    with pytest.raises(sqlite3.IntegrityError):
        store.insert_memory(duplicate)

    fetched = store.get_memory_by_id("dup-1")
    assert fetched is not None
    assert fetched.fact == "Original fact"
