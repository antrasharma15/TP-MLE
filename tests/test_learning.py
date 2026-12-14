"""Tests for learn-from-checks: source trust and per-category half-life."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tp_mle.extraction.provenance import DEFAULT_SOURCE_TRUST, MemorySource
from tp_mle.learning import OnlineCalibrator
from tests.test_lifecycle_engine import _build_engine


def test_trust_moves_with_confirmations_and_refutations() -> None:
    cal = OnlineCalibrator()
    base = DEFAULT_SOURCE_TRUST[MemorySource.AGENT_INFERENCE]
    assert cal.trust("agent_inference") == pytest.approx(base)
    for _ in range(10):
        cal.observe_source("agent_inference", correct=False)
    assert cal.trust("agent_inference") < base - 0.2
    for _ in range(40):
        cal.observe_source("tool", correct=True)
    assert cal.trust("tool") > DEFAULT_SOURCE_TRUST[MemorySource.TOOL]


def test_half_life_learned_from_change_observations() -> None:
    cal = OnlineCalibrator()
    assert cal.half_life("technology_stack", 90.0) == 90.0  # no data -> default
    for _ in range(20):
        cal.observe_change("technology_stack", 10.0, changed=True)
    fast = cal.half_life("technology_stack", 90.0)
    assert fast < 30.0
    cal2 = OnlineCalibrator()
    for _ in range(20):
        cal2.observe_change("technology_stack", 300.0, changed=False)
    assert cal2.half_life("technology_stack", 90.0) > 200.0


def test_calibrator_roundtrip(tmp_path: Path) -> None:
    cal = OnlineCalibrator()
    cal.observe_source("user", correct=False)
    cal.observe_change("general", 5.0, changed=True)
    cal.save(tmp_path / "c.json")
    loaded = OnlineCalibrator.load(tmp_path / "c.json")
    assert loaded.trust("user") == pytest.approx(cal.trust("user"))
    assert loaded.half_life("general", 180.0) == pytest.approx(cal.half_life("general", 180.0))


def test_engine_learns_from_refutation_and_persists(tmp_path: Path) -> None:
    engine, store, _, _ = _build_engine(tmp_path)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    before = engine.learned_parameters()

    for i in range(6):
        res = engine.ingest(f"Our app uses Angular {i}.", source="user", timestamp=t0)
        mem_id = res.outcomes[0].new_memory.memory_id
        engine.refute_memory(mem_id, refuted_at=t0 + timedelta(days=3))

    after = engine.learned_parameters()
    assert after["source_trust"]["user"] < before["source_trust"]["user"]
    cat = engine.decay_calculator.resolve_decay_category(res.outcomes[0].new_memory)[0]
    assert after["half_life_days"][cat] < before["half_life_days"][cat]
    # New memories from the user now start with the learned (lower) trust.
    new = engine.ingest("Our team uses Jira.", source="user", timestamp=t0)
    assert new.outcomes[0].new_memory.source_trust == pytest.approx(after["source_trust"]["user"])
    # Persisted next to the SQLite DB and reloaded by a fresh engine.
    engine2, *_ = _build_engine(tmp_path)
    assert engine2.learned_parameters() == engine.learned_parameters()
