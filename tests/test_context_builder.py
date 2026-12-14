"""Unit tests for Module 7A: ContextBuilder and token counting."""

from datetime import datetime, timedelta, timezone
import uuid

import pytest

from tp_mle.context import (
    ApproximateTokenCounter,
    BaseTokenCounter,
    BuiltContext,
    ContextBuilder,
    ContextExclusionReason,
)
from tp_mle.decay.schemas import TemporalDecayResult
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.retrieval.schemas import (
    DoubtAction,
    DoubtCheckResult,
    RetrievalResult,
    RetrievedMemoryItem,
    TaskGateDecision,
)


def _make_item(
    *,
    memory_id: str | None = None,
    fact: str = "Project frontend uses Angular.",
    slot_key: str = "project.frontend_framework",
    domain: str = "engineering",
    source: str = "user",
    source_trust: float = 0.90,
    effective_confidence: float = 0.90,
    final_score: float = 0.88,
    status: MemoryStatus = MemoryStatus.ACTIVE,
    gate_allowed: bool = True,
    doubt_action: DoubtAction = DoubtAction.USE_DIRECTLY,
    timestamp: datetime | None = None,
    last_verified_at: datetime | None = None,
) -> RetrievedMemoryItem:
    ts = timestamp or datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    mem_id = memory_id or str(uuid.uuid4())
    memory = Memory(
        memory_id=mem_id,
        fact=fact,
        slot_key=slot_key,
        domain=domain,
        source=source,
        source_trust=source_trust,
        confidence=effective_confidence,
        timestamp=ts,
        last_verified_at=last_verified_at,
        status=status,
    )
    decay = TemporalDecayResult(
        memory_id=mem_id,
        domain=domain,
        decay_category="technology_stack",
        original_confidence=effective_confidence,
        effective_confidence=effective_confidence,
        confidence_drop=0.0,
        half_life_days=90.0,
        decay_alpha=1.0,
            decay_beta=90.0,
        reference_timestamp=last_verified_at or ts,
        evaluation_timestamp=ts,
        elapsed_days=0.0,
        explanation="No decay.",
    )
    gate = TaskGateDecision(
        allowed=gate_allowed,
        domain_compatible=gate_allowed,
        task_relevance=0.85 if gate_allowed else 0.05,
        effective_confidence=effective_confidence,
        reason="Allowed." if gate_allowed else "Blocked by task gate.",
    )
    doubt = (
        DoubtCheckResult(
            belief=effective_confidence,
            risk=0.50,
            cost_of_checking=0.25,
            expected_error_cost=(1.0 - effective_confidence) * 0.50,
            passes_check=(doubt_action == DoubtAction.USE_DIRECTLY),
            action=doubt_action,
            explanation="Doubt decision.",
        )
        if gate_allowed
        else None
    )
    return RetrievedMemoryItem(
        memory=memory,
        semantic_score=0.90,
        keyword_score=0.70,
        relevance_score=0.84,
        effective_confidence=effective_confidence,
        final_score=final_score,
        decay_result=decay,
        gate_decision=gate,
        doubt_check=doubt,
    )


def test_selected_memories_included_and_ranked_with_provenance() -> None:
    ts = datetime(2026, 3, 1, 12, 0, tzinfo=timezone.utc)
    verified_ts = ts + timedelta(days=5)

    lower = _make_item(
        memory_id="m-ts",
        fact="Project uses TypeScript strict mode.",
        slot_key="project.language",
        domain="engineering",
        source="tool",
        source_trust=0.95,
        effective_confidence=0.85,
        final_score=0.75,
        timestamp=ts,
    )
    higher = _make_item(
        memory_id="m-ng",
        fact="Project frontend uses Angular.",
        slot_key="project.frontend_framework",
        domain="engineering",
        source="user",
        source_trust=0.90,
        effective_confidence=0.90,
        final_score=0.92,
        timestamp=ts,
        last_verified_at=verified_ts,
    )
    retrieval = RetrievalResult(
        query="Help me write an Angular component.",
        resolved_task_domain="engineering",
        selected_memories=[lower, higher],  # out of order intentionally
        verification_required=[],
        blocked_memories=[],
        total_candidates=2,
        explanation="2 selected.",
    )

    built = ContextBuilder().build("Help me write an Angular component.", retrieval)

    assert isinstance(built, BuiltContext)
    assert [e.memory_id for e in built.included_confirmed] == ["m-ng", "m-ts"]
    assert built.included_unverified == []
    assert "## Confirmed Context" in built.context_text
    assert "## Unverified" not in built.context_text

    # Provenance fields preserved in structured entries and rendered text
    first = built.included_confirmed[0]
    assert first.source == "user"
    assert first.source_trust == pytest.approx(0.90)
    assert first.effective_confidence == pytest.approx(0.90)
    assert first.reference_timestamp == verified_ts
    assert "id=m-ng" in built.context_text
    assert "slot=project.frontend_framework" in built.context_text
    assert "source=user" in built.context_text
    assert "trust=0.90" in built.context_text
    assert "confidence=0.90" in built.context_text
    assert verified_ts.isoformat() in built.context_text


def test_blocked_memories_excluded_completely() -> None:
    allowed = _make_item(
        memory_id="m-ng",
        fact="Project frontend uses Angular.",
        final_score=0.90,
    )
    blocked_bio = _make_item(
        memory_id="m-bio",
        fact="User studies microbiology.",
        slot_key="general.fact",
        domain="personal",
        gate_allowed=False,
    )
    retrieval = RetrievalResult(
        query="Help me write an Angular component.",
        resolved_task_domain="engineering",
        selected_memories=[allowed],
        verification_required=[],
        blocked_memories=[blocked_bio],
        total_candidates=2,
        explanation="1 selected, 1 blocked.",
    )

    built = ContextBuilder().build("Help me write an Angular component.", retrieval)

    assert [e.memory_id for e in built.included_confirmed] == ["m-ng"]
    assert "microbiology" not in built.context_text
    assert "m-bio" not in built.context_text
    assert len(built.excluded_items) == 1
    assert built.excluded_items[0].memory_id == "m-bio"
    assert (
        built.excluded_items[0].exclusion_reason
        == ContextExclusionReason.BLOCKED_BY_TASK_GATE
    )


def test_defense_in_depth_rejects_inactive_and_gate_failed_items() -> None:
    superseded = _make_item(
        memory_id="m-sup",
        fact="Project frontend uses React.",
        status=MemoryStatus.SUPERSEDED,
    )
    gate_denied = _make_item(
        memory_id="m-denied",
        fact="User prefers Python.",
        gate_allowed=True,
    )
    # Manually tamper gate_decision.allowed to False inside selected_memories
    gate_denied = gate_denied.model_copy(
        update={
            "gate_decision": gate_denied.gate_decision.model_copy(
                update={"allowed": False, "reason": "Manual gate denial."}
            )
        }
    )

    retrieval = RetrievalResult(
        query="Angular",
        selected_memories=[superseded, gate_denied],
        verification_required=[],
        blocked_memories=[],
        total_candidates=2,
        explanation="Tampered inputs.",
    )

    built = ContextBuilder().build("Angular", retrieval)

    assert built.included_confirmed == []
    assert built.included_unverified == []
    assert built.context_text == ""
    reasons = {e.memory_id: e.exclusion_reason for e in built.excluded_items}
    assert reasons["m-sup"] == ContextExclusionReason.INACTIVE_STATUS
    assert reasons["m-denied"] == ContextExclusionReason.BLOCKED_BY_TASK_GATE


def test_unverified_memories_separated_labelled_and_toggleable() -> None:
    confirmed = _make_item(
        memory_id="m-conf",
        fact="Project frontend uses Angular.",
        final_score=0.90,
        doubt_action=DoubtAction.USE_DIRECTLY,
    )
    unverified = _make_item(
        memory_id="m-verif",
        fact="My team lead is Arjun.",
        slot_key="team.lead",
        domain="team",
        effective_confidence=0.45,
        final_score=0.70,
        doubt_action=DoubtAction.VERIFY_BEFORE_USE,
    )
    # Even if placed in selected_memories, VERIFY_BEFORE_USE must never appear as confirmed
    misplaced_unverified = _make_item(
        memory_id="m-misplaced",
        fact="Backup database uses Redis.",
        slot_key="project.database",
        effective_confidence=0.40,
        final_score=0.65,
        doubt_action=DoubtAction.VERIFY_BEFORE_USE,
    )
    retrieval = RetrievalResult(
        query="Angular team context",
        selected_memories=[confirmed, misplaced_unverified],
        verification_required=[unverified],
        blocked_memories=[],
        total_candidates=3,
        explanation="Mixed.",
    )

    built = ContextBuilder().build("Angular team context", retrieval)
    assert [e.memory_id for e in built.included_confirmed] == ["m-conf"]
    assert [e.memory_id for e in built.included_unverified] == ["m-verif", "m-misplaced"]
    assert "## Confirmed Context" in built.context_text
    assert "## Unverified — Confirm Before Use" in built.context_text
    assert "must not be presented as established facts" in built.context_text.lower()
    assert "[UNVERIFIED | id=m-verif" in built.context_text

    # Disabling verification section excludes unverified items cleanly
    built_no_verif = ContextBuilder(include_verification_section=False).build(
        "Angular team context", retrieval
    )
    assert [e.memory_id for e in built_no_verif.included_confirmed] == ["m-conf"]
    assert built_no_verif.included_unverified == []
    assert "## Unverified" not in built_no_verif.context_text
    assert all(
        e.exclusion_reason == ContextExclusionReason.VERIFICATION_DISABLED
        for e in built_no_verif.excluded_items
    )


def test_token_budget_safety_margin_and_small_budget_handling() -> None:
    c1 = _make_item(memory_id="m-1", fact="Project uses Angular 18.", final_score=0.95)
    c2 = _make_item(
        memory_id="m-2",
        fact="Project uses NgRx for state management across modules.",
        final_score=0.80,
    )
    u1 = _make_item(
        memory_id="m-u1",
        fact="Team lead might be Arjun.",
        final_score=0.85,
        effective_confidence=0.40,
        doubt_action=DoubtAction.VERIFY_BEFORE_USE,
    )
    retrieval = RetrievalResult(
        query="Angular",
        selected_memories=[c1, c2],
        verification_required=[u1],
        blocked_memories=[],
        total_candidates=3,
        explanation="Budget test.",
    )

    # Budget allows c1 (plus margin) but not c2 or u1; confirmed prioritized over unverified
    builder = ContextBuilder(default_max_tokens=90, safety_margin_tokens=20)
    built = builder.build("Angular", retrieval)

    assert built.effective_token_budget == 70
    assert built.estimated_tokens <= built.effective_token_budget
    assert built.estimated_tokens + built.safety_margin_tokens <= built.token_budget
    assert [e.memory_id for e in built.included_confirmed] == ["m-1"]
    assert built.included_unverified == []
    assert built.truncated is True
    assert any(
        e.memory_id == "m-2"
        and e.exclusion_reason == ContextExclusionReason.TOKEN_BUDGET_EXCEEDED
        for e in built.excluded_items
    )
    assert any(
        e.memory_id == "m-u1"
        and e.exclusion_reason == ContextExclusionReason.TOKEN_BUDGET_EXCEEDED
        for e in built.excluded_items
    )

    # Extremely small budgets never overflow or crash
    tiny = builder.build("Angular", retrieval, max_tokens=10, safety_margin_tokens=5)
    assert tiny.included_confirmed == []
    assert tiny.included_unverified == []
    assert tiny.context_text == ""
    assert tiny.estimated_tokens == 0
    assert tiny.truncated is True

    zero_budget = builder.build("Angular", retrieval, max_tokens=0, safety_margin_tokens=0)
    assert zero_budget.context_text == ""
    assert zero_budget.estimated_tokens == 0


def test_max_unverified_items_default_limit_three() -> None:
    unverified = [
        _make_item(
            memory_id=f"u-{idx}",
            fact=f"Unverified candidate statement number {idx}.",
            effective_confidence=0.40,
            final_score=0.90 - idx * 0.05,
            doubt_action=DoubtAction.VERIFY_BEFORE_USE,
        )
        for idx in range(5)
    ]
    retrieval = RetrievalResult(
        query="Check facts",
        selected_memories=[],
        verification_required=unverified,
        blocked_memories=[],
        total_candidates=5,
        explanation="5 unverified.",
    )

    built = ContextBuilder(default_max_tokens=2000).build("Check facts", retrieval)
    assert [e.memory_id for e in built.included_unverified] == ["u-0", "u-1", "u-2"]
    limit_excluded = [
        e
        for e in built.excluded_items
        if e.exclusion_reason == ContextExclusionReason.MAX_UNVERIFIED_LIMIT
    ]
    assert [e.memory_id for e in limit_excluded] == ["u-3", "u-4"]
    assert built.truncated is True


def test_deduplication_removes_duplicate_ids_and_normalized_facts() -> None:
    first = _make_item(
        memory_id="m-1",
        fact="Project frontend uses Angular.",
        final_score=0.95,
    )
    dup_id = _make_item(
        memory_id="m-1",
        fact="Project frontend uses Angular 18.",
        final_score=0.80,
    )
    dup_fact = _make_item(
        memory_id="m-2",
        fact="  project   frontend uses angular ",
        final_score=0.70,
        doubt_action=DoubtAction.VERIFY_BEFORE_USE,
        effective_confidence=0.40,
    )
    retrieval = RetrievalResult(
        query="Angular",
        selected_memories=[first, dup_id],
        verification_required=[dup_fact],
        blocked_memories=[],
        total_candidates=3,
        explanation="Duplicates.",
    )

    built = ContextBuilder().build("Angular", retrieval)
    assert [e.memory_id for e in built.included_confirmed] == ["m-1"]
    assert built.included_unverified == []
    assert len(built.excluded_items) == 2
    assert all(
        e.exclusion_reason == ContextExclusionReason.DUPLICATE_MEMORY
        for e in built.excluded_items
    )


def test_empty_and_malformed_retrieval_results_and_counter_validation() -> None:
    builder = ContextBuilder()

    none_res = builder.build("Angular", None)
    assert none_res.context_text == ""
    assert none_res.estimated_tokens == 0
    assert none_res.included_confirmed == []

    empty_retrieval = RetrievalResult(
        query="Angular",
        selected_memories=[],
        verification_required=[],
        blocked_memories=[],
        total_candidates=0,
        explanation="Empty.",
    )
    empty_res = builder.build("Angular", empty_retrieval)
    assert empty_res.context_text == ""
    assert empty_res.estimated_tokens == 0

    with pytest.raises(TypeError):
        builder.build("Angular", "not-a-retrieval-result")  # type: ignore[arg-type]

    malformed_container = RetrievalResult.model_construct(
        query="Angular",
        resolved_task_domain=None,
        selected_memories=None,
        verification_required=[],
        blocked_memories=[],
        total_candidates=0,
        explanation="Malformed.",
    )
    with pytest.raises(ValueError):
        builder.build("Angular", malformed_container)

    # Malformed individual item missing doubt_check or memory must be excluded, never admitted
    valid_item = _make_item(memory_id="m-ok", fact="Project frontend uses Angular.")
    missing_doubt = RetrievedMemoryItem.model_construct(
        memory=valid_item.memory.model_copy(update={"memory_id": "m-nodoubt"}),
        semantic_score=0.9,
        keyword_score=0.5,
        relevance_score=0.78,
        effective_confidence=0.9,
        final_score=0.81,
        decay_result=valid_item.decay_result,
        gate_decision=valid_item.gate_decision,
        doubt_check=None,
    )
    missing_memory = RetrievedMemoryItem.model_construct(
        memory=None,
        semantic_score=0.9,
        keyword_score=0.5,
        relevance_score=0.78,
        effective_confidence=0.9,
        final_score=0.81,
        decay_result=valid_item.decay_result,
        gate_decision=valid_item.gate_decision,
        doubt_check=valid_item.doubt_check,
    )
    partial_malformed = RetrievalResult.model_construct(
        query="Angular",
        resolved_task_domain="engineering",
        selected_memories=[missing_doubt, missing_memory, valid_item],
        verification_required=[],
        blocked_memories=[],
        total_candidates=3,
        explanation="Partial malformed.",
    )
    built = builder.build("Angular", partial_malformed)
    assert [e.memory_id for e in built.included_confirmed] == ["m-ok"]
    invalid_excluded = [
        e
        for e in built.excluded_items
        if e.exclusion_reason == ContextExclusionReason.INVALID_ENTRY
    ]
    assert {e.memory_id for e in invalid_excluded} == {"m-nodoubt", "<invalid>"}

    # Token counter & builder validation
    with pytest.raises(ValueError):
        ApproximateTokenCounter(chars_per_token=0.0)
    with pytest.raises(ValueError):
        ContextBuilder(default_max_tokens=-1)

    class _CustomWordCounter(BaseTokenCounter):
        def count_tokens(self, text: str) -> int:
            return len(text.split())

    custom_built = ContextBuilder(
        token_counter=_CustomWordCounter(), safety_margin_tokens=0
    ).build("Angular", empty_retrieval)
    assert custom_built.estimated_tokens == 0
