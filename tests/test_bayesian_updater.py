"""Unit tests for TP-MLE experimental tempered Bayesian invalidation."""

from datetime import datetime, timezone
import math
from pathlib import Path

import pytest

from tp_mle.contradiction.schemas import ContradictionCheckResult, NLIRelation, NLIScores
from tp_mle.invalidation import (
    DEFAULT_SUPERSEDING_THRESHOLD,
    BayesianUpdater,
    BayesianUpdateResult,
)
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore


def _make_memory(
    *,
    memory_id: str,
    fact: str,
    source: str = "user",
    source_trust: float = 0.90,
    confidence: float = 0.90,
    status: MemoryStatus = MemoryStatus.ACTIVE,
) -> Memory:
    return Memory(
        memory_id=memory_id,
        fact=fact,
        slot_key="project.frontend_framework",
        domain="engineering",
        source=source,
        source_trust=source_trust,
        confidence=confidence,
        timestamp=datetime(2026, 3, 1, 10, 0, tzinfo=timezone.utc),
        status=status,
    )


def _make_check_result(
    *,
    existing: Memory,
    new: Memory,
    relation: NLIRelation,
    contradiction_prob: float,
    entailment_prob: float = 0.05,
    neutral_prob: float = 0.05,
) -> ContradictionCheckResult:
    return ContradictionCheckResult(
        candidate_memory_id=existing.memory_id,
        candidate_fact=existing.fact,
        candidate_slot_key=existing.slot_key,
        candidate_confidence=existing.confidence,
        new_memory_id=new.memory_id,
        new_fact=new.fact,
        relation=relation,
        scores=NLIScores(
            entailment=entailment_prob,
            contradiction=contradiction_prob,
            neutral=neutral_prob,
        ),
        explanation="Test NLI result.",
    )


def test_strong_contradiction_from_trustworthy_user_source() -> None:
    existing = _make_memory(
        memory_id="mem-react",
        fact="Our app uses React.",
        confidence=0.90,
    )
    new = _make_memory(
        memory_id="mem-angular",
        fact="We moved to Angular.",
        source="user",
        source_trust=0.90,
        confidence=0.90,
    )
    check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.92,
        entailment_prob=0.03,
        neutral_prob=0.05,
    )

    updater = BayesianUpdater()
    result = updater.update(existing, new, check)

    # Analytical reference: O_prior = 9.0, LR = 1/9, O_post = 9.0 * (1/9) ** 0.92
    o_prior = 0.90 / 0.10
    lr = 0.10 / 0.90
    o_post = o_prior * (lr ** 0.92)
    expected_posterior = o_post / (1.0 + o_post)

    assert isinstance(result, BayesianUpdateResult)
    assert result.existing_memory_id == "mem-react"
    assert result.new_memory_id == "mem-angular"
    assert result.prior_confidence == pytest.approx(0.90)
    assert result.source_reliability == pytest.approx(0.90)
    assert result.contradiction_probability == pytest.approx(0.92)
    assert result.updated_confidence == pytest.approx(expected_posterior, abs=1e-9)
    assert result.confidence_change == pytest.approx(expected_posterior - 0.90, abs=1e-9)
    assert result.superseding_threshold == pytest.approx(DEFAULT_SUPERSEDING_THRESHOLD)
    assert result.eligible_for_superseding is False


def test_weak_contradiction_produces_smaller_confidence_drop() -> None:
    existing = _make_memory(memory_id="mem-react", fact="Our app uses React.", confidence=0.90)
    new = _make_memory(memory_id="mem-angular", fact="We moved to Angular.", source_trust=0.90)

    weak_check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.35,
        entailment_prob=0.30,
        neutral_prob=0.35,
    )
    strong_check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.95,
        entailment_prob=0.02,
        neutral_prob=0.03,
    )

    updater = BayesianUpdater()
    weak_res = updater.update(existing, new, weak_check)
    strong_res = updater.update(existing, new, strong_check)

    assert weak_res.updated_confidence < existing.confidence
    assert weak_res.updated_confidence > strong_res.updated_confidence


def test_agent_inference_contradiction_reflects_lower_trust() -> None:
    existing = _make_memory(memory_id="mem-react", fact="Our app uses React.", confidence=0.80)
    # Default agent_inference trust is 0.50 -> LR = (1 - 0.5) / 0.5 = 1.0 -> no change
    guess = _make_memory(
        memory_id="mem-guess",
        fact="The app might use Angular.",
        source="agent_inference",
        source_trust=0.50,
        confidence=0.50,
    )
    check = _make_check_result(
        existing=existing,
        new=guess,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.90,
    )

    updater = BayesianUpdater()
    result_default = updater.update(existing, guess, check)
    assert result_default.source_reliability == pytest.approx(0.50)
    assert result_default.updated_confidence == pytest.approx(0.80)
    assert result_default.confidence_change == pytest.approx(0.0)

    # Configured slightly-above-chance inference trust (0.60) drops confidence much less than user (0.90)
    updater_custom_guess = BayesianUpdater(trust_weights={"agent_inference": 0.60})
    result_custom_guess = updater_custom_guess.update(existing, guess, check)

    user_new = _make_memory(
        memory_id="mem-guess",
        fact="We moved to Angular.",
        source="user",
        source_trust=0.90,
    )
    user_result = updater.update(existing, user_new, check)

    assert result_custom_guess.updated_confidence < 0.80
    assert result_custom_guess.updated_confidence > user_result.updated_confidence


def test_entailment_leaves_confidence_unchanged() -> None:
    existing = _make_memory(memory_id="mem-1", fact="Our app uses React.", confidence=0.85)
    new = _make_memory(memory_id="mem-2", fact="Frontend uses React.", source_trust=0.95)
    check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.ENTAILMENT,
        contradiction_prob=0.02,
        entailment_prob=0.94,
        neutral_prob=0.04,
    )

    result = BayesianUpdater().update(existing, new, check)
    assert result.updated_confidence == pytest.approx(0.85)
    assert result.confidence_change == pytest.approx(0.0)
    assert result.eligible_for_superseding is False


def test_neutral_leaves_confidence_unchanged() -> None:
    existing = _make_memory(memory_id="mem-1", fact="Our app uses React.", confidence=0.75)
    new = _make_memory(memory_id="mem-2", fact="Repo is on GitHub.", source_trust=0.90)
    check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.NEUTRAL,
        contradiction_prob=0.05,
        entailment_prob=0.05,
        neutral_prob=0.90,
    )

    result = BayesianUpdater().update(existing, new, check)
    assert result.updated_confidence == pytest.approx(0.75)
    assert result.confidence_change == pytest.approx(0.0)
    assert result.eligible_for_superseding is False


def test_configurable_superseding_threshold() -> None:
    existing = _make_memory(memory_id="mem-1", fact="Our app uses React.", confidence=0.90)
    new = _make_memory(memory_id="mem-2", fact="Our app uses Angular.", source_trust=0.90)
    check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.95,
    )

    strict_updater = BayesianUpdater(superseding_threshold=0.30)
    lenient_updater = BayesianUpdater(superseding_threshold=0.60)

    strict_result = strict_updater.update(existing, new, check)
    lenient_result = lenient_updater.update(existing, new, check)

    assert strict_result.updated_confidence == pytest.approx(
        lenient_result.updated_confidence
    )
    assert strict_result.eligible_for_superseding is False
    assert lenient_result.eligible_for_superseding is True


def test_confidence_boundary_values_zero_and_one() -> None:
    new = _make_memory(memory_id="mem-new", fact="Our app uses Angular.", source_trust=0.90)
    updater = BayesianUpdater()

    mem_zero = _make_memory(memory_id="mem-zero", fact="Our app uses React.", confidence=0.0)
    check_zero = _make_check_result(
        existing=mem_zero,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.90,
    )
    res_zero = updater.update(mem_zero, new, check_zero)
    assert math.isfinite(res_zero.updated_confidence)
    assert 0.0 <= res_zero.updated_confidence <= 1.0
    assert res_zero.updated_confidence < 1e-6
    assert res_zero.eligible_for_superseding is True

    mem_one = _make_memory(memory_id="mem-one", fact="Our app uses React.", confidence=1.0)
    check_one = _make_check_result(
        existing=mem_one,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.90,
    )
    res_one = updater.update(mem_one, new, check_one)
    assert math.isfinite(res_one.updated_confidence)
    assert 0.0 <= res_one.updated_confidence <= 1.0

    # c == 0.0 should preserve exact confidence even when prior is 0.0 or 1.0
    check_c_zero = _make_check_result(
        existing=mem_one,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.0,
    )
    assert updater.update(mem_one, new, check_c_zero).updated_confidence == pytest.approx(1.0)


def test_source_reliability_boundary_values_zero_and_one() -> None:
    existing = _make_memory(memory_id="mem-1", fact="Our app uses React.", confidence=0.90)
    updater = BayesianUpdater()

    perfect_source = _make_memory(
        memory_id="mem-tool",
        fact="Our app uses Angular.",
        source="tool",
        source_trust=1.0,
    )
    check_perfect = _make_check_result(
        existing=existing,
        new=perfect_source,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=1.0,
    )
    res_perfect = updater.update(existing, perfect_source, check_perfect)
    assert math.isfinite(res_perfect.updated_confidence)
    assert res_perfect.updated_confidence < 1e-6
    assert res_perfect.eligible_for_superseding is True

    zero_source = _make_memory(
        memory_id="mem-untrusted",
        fact="Our app uses Angular.",
        source="agent_inference",
        source_trust=0.0,
    )
    check_zero = _make_check_result(
        existing=existing,
        new=zero_source,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.90,
    )
    res_zero = updater.update(existing, zero_source, check_zero)
    assert res_zero.updated_confidence == pytest.approx(0.90)
    assert res_zero.confidence_change == pytest.approx(0.0)
    assert res_zero.eligible_for_superseding is False
    assert "insufficient" in res_zero.explanation.lower()


@pytest.mark.parametrize("low_reliability", [0.0, 0.25, 0.50])
def test_reliability_at_or_below_half_does_not_update_confidence(
    low_reliability: float,
) -> None:
    updater = BayesianUpdater(superseding_threshold=0.30)

    high_prior = _make_memory(
        memory_id="mem-high", fact="Our app uses React.", confidence=0.85
    )
    low_prior = _make_memory(
        memory_id="mem-low", fact="Our app uses React.", confidence=0.25
    )
    unreliable_new = _make_memory(
        memory_id="mem-new",
        fact="Our app uses Angular.",
        source="agent_inference",
        source_trust=low_reliability,
    )

    check_high = _make_check_result(
        existing=high_prior,
        new=unreliable_new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.95,
    )
    res_high = updater.update(high_prior, unreliable_new, check_high)
    assert res_high.updated_confidence == pytest.approx(0.85)
    assert res_high.confidence_change == pytest.approx(0.0)
    assert res_high.eligible_for_superseding is False
    assert "insufficient" in res_high.explanation.lower()

    # Eligibility must still reflect the unchanged confidence against threshold
    check_low = _make_check_result(
        existing=low_prior,
        new=unreliable_new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.95,
    )
    res_low = updater.update(low_prior, unreliable_new, check_low)
    assert res_low.updated_confidence == pytest.approx(0.25)
    assert res_low.confidence_change == pytest.approx(0.0)
    assert res_low.eligible_for_superseding is True
    assert "insufficient" in res_low.explanation.lower()


def test_reliability_above_half_still_updates_confidence() -> None:
    existing = _make_memory(
        memory_id="mem-1", fact="Our app uses React.", confidence=0.85
    )
    reliable_new = _make_memory(
        memory_id="mem-2",
        fact="Our app uses Angular.",
        source="user",
        source_trust=0.75,
    )
    check = _make_check_result(
        existing=existing,
        new=reliable_new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.90,
    )

    o_prior = 0.85 / 0.15
    lr = 0.25 / 0.75
    o_post = o_prior * (lr ** 0.90)
    expected = o_post / (1.0 + o_post)

    result = BayesianUpdater().update(existing, reliable_new, check)
    assert result.updated_confidence == pytest.approx(expected, abs=1e-9)
    assert result.confidence_change == pytest.approx(expected - 0.85, abs=1e-9)
    assert result.updated_confidence < 0.85


def test_invalid_probabilities_thresholds_and_mismatched_ids() -> None:
    with pytest.raises(ValueError):
        BayesianUpdater(superseding_threshold=-0.1)
    with pytest.raises(ValueError):
        BayesianUpdater(superseding_threshold=1.1)
    with pytest.raises(ValueError):
        BayesianUpdater(superseding_threshold=float("nan"))
    with pytest.raises(ValueError):
        BayesianUpdater(epsilon=0.0)
    with pytest.raises(ValueError):
        BayesianUpdater(epsilon=0.5)
    with pytest.raises(ValueError):
        BayesianUpdater(trust_weights={"user": 1.5})

    existing = _make_memory(memory_id="mem-1", fact="Our app uses React.", confidence=0.90)
    new = _make_memory(memory_id="mem-2", fact="Our app uses Angular.", source_trust=0.90)
    other = _make_memory(memory_id="mem-other", fact="Other", source_trust=0.90)

    updater = BayesianUpdater()

    mismatched = _make_check_result(
        existing=other,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.90,
    )
    with pytest.raises(ValueError):
        updater.update(existing, new, mismatched)

    # Bypass Pydantic field validation via model_construct to verify runtime guards
    bad_check = ContradictionCheckResult.model_construct(
        candidate_memory_id="mem-1",
        candidate_fact=existing.fact,
        candidate_slot_key=existing.slot_key,
        candidate_confidence=existing.confidence,
        new_memory_id="mem-2",
        new_fact=new.fact,
        relation=NLIRelation.CONTRADICTION,
        scores=NLIScores.model_construct(
            entailment=0.0, contradiction=float("nan"), neutral=0.0
        ),
        explanation="Bad score",
    )
    with pytest.raises(ValueError):
        updater.update(existing, new, bad_check)


def test_no_database_mutation_and_no_memory_status_mutation(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "test_invalidation.db")
    existing = _make_memory(
        memory_id="mem-react",
        fact="Our app uses React.",
        confidence=0.90,
        status=MemoryStatus.ACTIVE,
    )
    store.insert_memory(existing)

    new = _make_memory(
        memory_id="mem-angular",
        fact="Our app uses Angular.",
        source="tool",
        source_trust=0.95,
        confidence=0.95,
    )
    check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.98,
    )

    # Even with a high threshold where eligible_for_superseding=True, nothing is mutated.
    result = BayesianUpdater(superseding_threshold=0.50).update(existing, new, check)
    assert result.eligible_for_superseding is True

    assert existing.confidence == pytest.approx(0.90)
    assert existing.status == MemoryStatus.ACTIVE
    assert new.status == MemoryStatus.ACTIVE

    persisted = store.get_memory_by_id("mem-react")
    assert persisted is not None
    assert persisted.confidence == pytest.approx(0.90)
    assert persisted.status == MemoryStatus.ACTIVE
    assert store.get_memory_by_id("mem-angular") is None


def test_repeated_evidence_compounds_sequentially_deduplication_deferred() -> None:
    """Repeated evidence compounds sequentially; deduplication is deferred to orchestration."""
    existing = _make_memory(memory_id="mem-react", fact="Our app uses React.", confidence=0.90)
    new = _make_memory(
        memory_id="mem-angular",
        fact="We moved to Angular.",
        source="user",
        source_trust=0.90,
    )
    check = _make_check_result(
        existing=existing,
        new=new,
        relation=NLIRelation.CONTRADICTION,
        contradiction_prob=0.92,
    )

    updater = BayesianUpdater()
    first = updater.update(existing, new, check)

    # Simulate feeding the updated confidence back in without external deduplication
    after_first = existing.model_copy(update={"confidence": first.updated_confidence})
    second = updater.update(after_first, new, check)

    assert second.updated_confidence < first.updated_confidence
    assert second.eligible_for_superseding is True


def test_full_contradiction_matches_proposal_formula() -> None:
    """With c=1 the tempered update equals b' = b(1-r) / [b(1-r) + (1-b) r]."""
    updater = BayesianUpdater()
    for b, r in [(0.9, 0.9), (0.6, 0.95), (0.8, 0.7)]:
        got = updater._tempered_posterior(b, r, 1.0)
        assert got == pytest.approx(b * (1 - r) / (b * (1 - r) + (1 - b) * r), abs=1e-9)
