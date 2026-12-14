"""Unit tests for dynamic temporal confidence decay and SQLite timestamp migration."""

from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import sqlite3
import uuid

import pytest

from tp_mle.decay import (
    DEFAULT_DOMAIN_HALF_LIVES,
    TemporalDecayCalculator,
    TemporalDecayResult,
)
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore


def _make_memory(
    *,
    memory_id: str | None = None,
    fact: str = "Our app uses React.",
    slot_key: str = "general.fact",
    domain: str = "general",
    confidence: float = 0.80,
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
        timestamp=timestamp or datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        last_verified_at=last_verified_at,
        status=status,
    )


def test_exact_half_life_and_two_half_lives_calculation() -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    memory = _make_memory(
        domain="technology_stack",
        confidence=0.80,
        timestamp=created,
    )
    calc = TemporalDecayCalculator()

    at_one_half_life = calc.compute_effective_confidence(
        memory, current_time=created + timedelta(days=90)
    )
    assert isinstance(at_one_half_life, TemporalDecayResult)
    assert at_one_half_life.half_life_days == pytest.approx(90.0)
    assert at_one_half_life.decay_beta == pytest.approx((90.0 / (math.sqrt(2.0) - 1.0)))  # alpha=2
    assert at_one_half_life.elapsed_days == pytest.approx(90.0)
    assert at_one_half_life.effective_confidence == pytest.approx(0.40, abs=1e-9)
    assert at_one_half_life.confidence_drop == pytest.approx(-0.40, abs=1e-9)

    at_two_half_lives = calc.compute_effective_confidence(
        memory, current_time=created + timedelta(days=180)
    )
    assert at_two_half_lives.elapsed_days == pytest.approx(180.0)
    # Power-law (alpha=2): heavier tail than exponential's 0.20
    beta = (90.0 / (math.sqrt(2.0) - 1.0))
    assert at_two_half_lives.effective_confidence == pytest.approx(
        0.80 * (beta / (beta + 180.0)) ** 2, abs=1e-9
    )


def test_alpha_keeps_half_life_and_changes_tail() -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    memory = _make_memory(domain="technology_stack", confidence=0.80, timestamp=created)
    calc = TemporalDecayCalculator(alpha=1.0)
    at_h = calc.compute_effective_confidence(memory, current_time=created + timedelta(days=90))
    assert at_h.effective_confidence == pytest.approx(0.40, abs=1e-9)
    at_2h = calc.compute_effective_confidence(memory, current_time=created + timedelta(days=180))
    assert at_2h.effective_confidence == pytest.approx(0.80 * 90.0 / 270.0, abs=1e-9)


def test_domain_specific_decay_rates_across_categories() -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    eval_time = created + timedelta(days=30)
    calc = TemporalDecayCalculator()

    results = {
        domain: calc.compute_effective_confidence(
            _make_memory(domain=domain, confidence=0.90, timestamp=created),
            current_time=eval_time,
        )
        for domain in DEFAULT_DOMAIN_HALF_LIVES
    }

    assert results["temporary_deadline"].effective_confidence < results["project_status"].effective_confidence
    assert results["project_status"].effective_confidence < results["technology_stack"].effective_confidence
    assert results["technology_stack"].effective_confidence < results["work_preferences"].effective_confidence
    assert results["work_preferences"].effective_confidence < results["stable_preferences"].effective_confidence
    assert results["project_status"].effective_confidence == pytest.approx(0.45, abs=1e-9)


def test_domain_aliases_and_slot_key_precedence() -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    calc = TemporalDecayCalculator()

    # Domain aliases map existing extractor domains to decay categories
    assert calc.resolve_decay_category(_make_memory(domain="engineering")) == (
        "technology_stack",
        90.0,
    )
    assert calc.resolve_decay_category(_make_memory(domain="preferences")) == (
        "work_preferences",
        180.0,
    )
    assert calc.resolve_decay_category(_make_memory(domain="project")) == (
        "project_status",
        30.0,
    )
    assert calc.resolve_decay_category(_make_memory(domain="personal")) == (
        "stable_preferences",
        365.0,
    )
    assert calc.resolve_decay_category(_make_memory(domain="general")) == (
        "general",
        180.0,
    )

    # Slot-key mapping takes precedence over domain alias
    deadline_in_engineering = _make_memory(
        slot_key="project.deadline",
        domain="engineering",
        confidence=0.80,
        timestamp=created,
    )
    res = calc.compute_effective_confidence(
        deadline_in_engineering, current_time=created + timedelta(days=7)
    )
    assert res.decay_category == "temporary_deadline"
    assert res.half_life_days == pytest.approx(7.0)
    assert res.effective_confidence == pytest.approx(0.40, abs=1e-9)

    frontend_mem = _make_memory(
        slot_key="project.frontend_framework", domain="general"
    )
    assert calc.resolve_decay_category(frontend_mem) == ("technology_stack", 90.0)

    status_mem = _make_memory(slot_key="project.status", domain="general")
    assert calc.resolve_decay_category(status_mem) == ("project_status", 30.0)


def test_unknown_domain_falls_back_to_general() -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    calc = TemporalDecayCalculator()
    mem = _make_memory(
        slot_key="marketing.campaign",
        domain="unrecognized_domain",
        confidence=0.80,
        timestamp=created,
    )

    res = calc.compute_effective_confidence(
        mem, current_time=created + timedelta(days=180)
    )
    assert res.decay_category == "general"
    assert res.half_life_days == pytest.approx(180.0)
    assert res.effective_confidence == pytest.approx(0.40, abs=1e-9)


def test_custom_decay_configuration() -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    calc = TemporalDecayCalculator(
        domain_half_lives={"custom_fast": 5.0, "general": 100.0},
        domain_aliases={"research": "custom_fast"},
        slot_key_categories={"paper.due": "custom_fast"},
    )

    mem_alias = _make_memory(domain="research", confidence=1.0, timestamp=created)
    res_alias = calc.compute_effective_confidence(
        mem_alias, current_time=created + timedelta(days=5)
    )
    assert res_alias.decay_category == "custom_fast"
    assert res_alias.effective_confidence == pytest.approx(0.50, abs=1e-9)

    mem_unknown = _make_memory(domain="other", confidence=1.0, timestamp=created)
    res_unknown = calc.compute_effective_confidence(
        mem_unknown, current_time=created + timedelta(days=100)
    )
    assert res_unknown.decay_category == "general"
    assert res_unknown.effective_confidence == pytest.approx(0.50, abs=1e-9)


def test_dynamic_non_compounding_calculation_and_batch() -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    mem_a = _make_memory(
        memory_id="a", domain="technology_stack", confidence=0.90, timestamp=created
    )
    mem_b = _make_memory(
        memory_id="b", domain="temporary_deadline", confidence=0.90, timestamp=created
    )
    calc = TemporalDecayCalculator()

    # Evaluating repeatedly at different times always starts from C0 = 0.90
    day_30 = calc.compute_effective_confidence(
        mem_a, current_time=created + timedelta(days=30)
    )
    day_90 = calc.compute_effective_confidence(
        mem_a, current_time=created + timedelta(days=90)
    )
    assert day_30.original_confidence == pytest.approx(0.90)
    assert day_90.original_confidence == pytest.approx(0.90)
    assert day_90.effective_confidence == pytest.approx(0.45, abs=1e-9)

    batch = calc.compute_batch([mem_a, mem_b], current_time=created + timedelta(days=7))
    assert len(batch) == 2
    assert batch[0].memory_id == "a"
    assert batch[1].memory_id == "b"
    assert batch[1].effective_confidence == pytest.approx(0.45, abs=1e-9)


def test_reverification_timestamp_precedence_and_sqlite_refresh(tmp_path: Path) -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    reverified = created + timedelta(days=80)
    explicit_override = created + timedelta(days=90)

    store = SQLiteMemoryStore(tmp_path / "reverify.db")
    mem = _make_memory(
        memory_id="mem-reverify",
        domain="technology_stack",
        confidence=0.90,
        timestamp=created,
    )
    store.insert_memory(mem)

    # Refresh verification timestamp without overwriting creation timestamp
    assert store.update_last_verified_at("mem-reverify", reverified) is True
    assert store.update_last_verified_at("missing-id", reverified) is False

    refreshed = store.get_memory_by_id("mem-reverify")
    assert refreshed is not None
    assert refreshed.timestamp == created
    assert refreshed.last_verified_at == reverified

    calc = TemporalDecayCalculator()
    # Uses memory.last_verified_at (10 days elapsed instead of 90)
    res_from_stored = calc.compute_effective_confidence(
        refreshed, current_time=created + timedelta(days=90)
    )
    assert res_from_stored.reference_timestamp == reverified
    assert res_from_stored.elapsed_days == pytest.approx(10.0)
    expected_10d = 0.90 * ((90.0 / (math.sqrt(2.0) - 1.0)) / ((90.0 / (math.sqrt(2.0) - 1.0)) + 10.0)) ** 2
    assert res_from_stored.effective_confidence == pytest.approx(expected_10d, abs=1e-9)

    # Explicit override takes highest precedence over memory.last_verified_at
    res_override = calc.compute_effective_confidence(
        refreshed,
        current_time=created + timedelta(days=90),
        last_verified_at=explicit_override,
    )
    assert res_override.reference_timestamp == explicit_override
    assert res_override.elapsed_days == pytest.approx(0.0)
    assert res_override.effective_confidence == pytest.approx(0.90)


def test_future_timestamp_clamped_to_zero_elapsed_days() -> None:
    created = datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc)
    eval_before_creation = created - timedelta(days=15)
    mem = _make_memory(domain="technology_stack", confidence=0.85, timestamp=created)

    res = TemporalDecayCalculator().compute_effective_confidence(
        mem, current_time=eval_before_creation
    )
    assert res.elapsed_days == pytest.approx(0.0)
    assert res.effective_confidence == pytest.approx(0.85)
    assert res.confidence_drop == pytest.approx(0.0)
    assert "future" in res.explanation.lower()


def test_missing_timestamp_handled_safely() -> None:
    legacy_like = Memory.model_construct(
        memory_id="mem-missing-ts",
        fact="Some fact",
        slot_key="general.fact",
        domain="general",
        source="user",
        source_trust=0.90,
        confidence=0.75,
        timestamp=None,
        last_verified_at=None,
        status=MemoryStatus.ACTIVE,
    )

    res = TemporalDecayCalculator().compute_effective_confidence(
        legacy_like, current_time=datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)
    )
    assert res.reference_timestamp is None
    assert res.elapsed_days == pytest.approx(0.0)
    assert res.effective_confidence == pytest.approx(0.75)
    assert res.confidence_drop == pytest.approx(0.0)
    assert "missing" in res.explanation.lower()


def test_invalid_half_lives_and_confidence_raise_value_error() -> None:
    for bad_hl in (0.0, -7.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            TemporalDecayCalculator(domain_half_lives={"temporary_deadline": bad_hl})

    with pytest.raises(ValueError):
        TemporalDecayCalculator(default_category="nonexistent")

    calc = TemporalDecayCalculator()
    for bad_conf in (-0.1, 1.2, float("nan")):
        bad_mem = Memory.model_construct(
            memory_id="bad-conf",
            fact="Bad",
            slot_key="general.fact",
            domain="general",
            source="user",
            source_trust=0.9,
            confidence=bad_conf,
            timestamp=datetime(2026, 1, 1, tzinfo=timezone.utc),
            last_verified_at=None,
            status=MemoryStatus.ACTIVE,
        )
        with pytest.raises(ValueError):
            calc.compute_effective_confidence(bad_mem)


def test_timezone_normalization_naive_and_offset_datetimes() -> None:
    # 2026-01-01 05:30:00+05:30 == 2026-01-01 00:00:00+00:00
    ist = timezone(timedelta(hours=5, minutes=30))
    created_ist = datetime(2026, 1, 1, 5, 30, tzinfo=ist)
    eval_naive_utc = datetime(2026, 1, 31, 0, 0)  # treated as UTC -> exactly 30 days

    mem = _make_memory(domain="project_status", confidence=0.80, timestamp=created_ist)
    res = TemporalDecayCalculator().compute_effective_confidence(
        mem, current_time=eval_naive_utc
    )

    assert res.reference_timestamp is not None
    assert res.reference_timestamp.tzinfo == timezone.utc
    assert res.evaluation_timestamp.tzinfo == timezone.utc
    assert res.elapsed_days == pytest.approx(30.0)
    assert res.effective_confidence == pytest.approx(0.40, abs=1e-9)


def test_decay_calculation_does_not_mutate_memory_or_sqlite(tmp_path: Path) -> None:
    created = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    store = SQLiteMemoryStore(tmp_path / "immutable.db")
    mem = _make_memory(
        memory_id="mem-immutable",
        domain="temporary_deadline",
        confidence=0.90,
        timestamp=created,
    )
    store.insert_memory(mem)

    calc = TemporalDecayCalculator()
    res = calc.compute_effective_confidence(
        mem, current_time=created + timedelta(days=14)
    )
    assert res.effective_confidence == pytest.approx(0.90 * ((7.0 / (math.sqrt(2.0) - 1.0)) / (7.0 / (math.sqrt(2.0) - 1.0) + 14.0)) ** 2, abs=1e-9)

    # Original in-memory object and SQLite row must remain completely unchanged
    assert mem.confidence == pytest.approx(0.90)
    assert mem.last_verified_at is None
    assert mem.status == MemoryStatus.ACTIVE

    persisted = store.get_memory_by_id("mem-immutable")
    assert persisted is not None
    assert persisted.confidence == pytest.approx(0.90)
    assert persisted.timestamp == created
    assert persisted.last_verified_at is None
    assert persisted.status == MemoryStatus.ACTIVE


def test_sqlite_migration_adds_last_verified_at_to_legacy_database(
    tmp_path: Path,
) -> None:
    legacy_db = tmp_path / "legacy_tp_mle.db"
    created_iso = "2026-01-01T10:00:00+00:00"

    # Simulate an existing Phase 1-4 database without last_verified_at column
    with sqlite3.connect(legacy_db) as conn:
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
            INSERT INTO memories (
                memory_id, fact, slot_key, domain, source,
                source_trust, confidence, timestamp, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "legacy-1",
                "Our app uses React.",
                "project.frontend_framework",
                "engineering",
                "user",
                0.90,
                0.90,
                created_iso,
                "active",
            ),
        )

    store = SQLiteMemoryStore(legacy_db)

    with sqlite3.connect(legacy_db) as conn:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()
        }
    assert "last_verified_at" in columns

    migrated = store.get_memory_by_id("legacy-1")
    assert migrated is not None
    assert migrated.timestamp == datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    assert migrated.last_verified_at is None

    # Can explicitly reverify migrated record without altering creation timestamp
    verified_time = datetime(2026, 2, 1, 10, 0, tzinfo=timezone.utc)
    assert store.update_last_verified_at("legacy-1", verified_time) is True
    updated = store.get_memory_by_id("legacy-1")
    assert updated is not None
    assert updated.timestamp == datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    assert updated.last_verified_at == verified_time
