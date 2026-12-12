"""Prompt context builder with strict safety, provenance, and token-budget checks."""

from datetime import datetime
import math
import re

from tp_mle.context.schemas import (
    BuiltContext,
    ContextExclusionReason,
    ContextExclusionRecord,
    ContextMemoryEntry,
)
from tp_mle.context.token_counter import ApproximateTokenCounter, BaseTokenCounter
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.retrieval.schemas import (
    DoubtAction,
    DoubtCheckResult,
    RetrievalResult,
    RetrievedMemoryItem,
    TaskGateDecision,
)

_CONFIRMED_HEADER = "## Confirmed Context"
_UNVERIFIED_HEADER = (
    "## Unverified — Confirm Before Use\n"
    "INSTRUCTION: The memories below require verification and must NOT be "
    "presented as established facts. Confirm with the user or an authoritative "
    "tool before relying on them."
)

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_fact_key(fact: str) -> str:
    """Normalize whitespace, casing, and trailing punctuation for deduplication."""
    collapsed = _WHITESPACE_RE.sub(" ", fact).strip().lower()
    return collapsed.rstrip(".!?")


class ContextBuilder:
    """Builds a safe, provenance-preserving, budget-bounded LLM context string."""

    def __init__(
        self,
        *,
        token_counter: BaseTokenCounter | None = None,
        default_max_tokens: int = 800,
        safety_margin_tokens: int = 20,
        include_verification_section: bool = True,
        max_unverified_items: int = 3,
        deduplicate_facts: bool = True,
    ) -> None:
        if default_max_tokens < 0:
            raise ValueError(
                f"default_max_tokens must be >= 0, got {default_max_tokens!r}."
            )
        if safety_margin_tokens < 0:
            raise ValueError(
                f"safety_margin_tokens must be >= 0, got {safety_margin_tokens!r}."
            )
        if max_unverified_items < 0:
            raise ValueError(
                f"max_unverified_items must be >= 0, got {max_unverified_items!r}."
            )

        self.token_counter: BaseTokenCounter = (
            token_counter if token_counter is not None else ApproximateTokenCounter()
        )
        self.default_max_tokens = default_max_tokens
        self.safety_margin_tokens = safety_margin_tokens
        self.include_verification_section = include_verification_section
        self.max_unverified_items = max_unverified_items
        self.deduplicate_facts = deduplicate_facts

    @staticmethod
    def _validate_item(item: object) -> tuple[bool, str]:
        """Verify an item has valid Memory, gate_decision, and doubt_check fields."""
        if not isinstance(item, RetrievedMemoryItem):
            return False, "Item is not a RetrievedMemoryItem."
        if not isinstance(item.memory, Memory):
            return False, "Missing or invalid Memory object."
        if not item.memory.memory_id or not item.memory.fact.strip():
            return False, "Memory is missing memory_id or non-empty fact."
        if not isinstance(item.gate_decision, TaskGateDecision):
            return False, "Missing or invalid TaskGateDecision."
        if not isinstance(item.doubt_check, DoubtCheckResult):
            return False, "Missing or invalid DoubtCheckResult."
        if not (
            math.isfinite(item.effective_confidence)
            and 0.0 <= item.effective_confidence <= 1.0
        ):
            return False, "Invalid effective_confidence score."
        if not (math.isfinite(item.final_score) and 0.0 <= item.final_score <= 1.0):
            return False, "Invalid final_score."
        return True, ""

    @staticmethod
    def _safe_exclusion_metadata(item: object) -> tuple[str, str | None, str | None]:
        """Extract identifier metadata safely even from malformed items."""
        memory = getattr(item, "memory", None)
        if memory is None:
            return "<invalid>", None, None
        mem_id = str(getattr(memory, "memory_id", "") or "<invalid>")
        slot_key = getattr(memory, "slot_key", None)
        domain = getattr(memory, "domain", None)
        return (
            mem_id,
            str(slot_key) if slot_key is not None else None,
            str(domain) if domain is not None else None,
        )

    @staticmethod
    def _reference_timestamp(memory: Memory) -> datetime:
        """Return the active reference timestamp (last_verified_at or creation timestamp)."""
        return (
            memory.last_verified_at
            if memory.last_verified_at is not None
            else memory.timestamp
        )

    @classmethod
    def _format_entry_line(cls, entry: ContextMemoryEntry) -> str:
        """Format a single memory line preserving ID and provenance."""
        ref_ts = entry.reference_timestamp.isoformat()
        prefix = "UNVERIFIED | " if entry.verification_required else ""
        return (
            f"- [{prefix}id={entry.memory_id} | slot={entry.slot_key} | "
            f"domain={entry.domain} | source={entry.source} | "
            f"trust={entry.source_trust:.2f} | confidence={entry.effective_confidence:.2f} | "
            f"ref_time={ref_ts}] {entry.fact}"
        )

    @classmethod
    def _render_context(
        cls,
        confirmed: list[ContextMemoryEntry],
        unverified: list[ContextMemoryEntry],
    ) -> str:
        """Render complete prompt context with separated Confirmed and Unverified sections."""
        sections: list[str] = []
        if confirmed:
            lines = [_CONFIRMED_HEADER, *(cls._format_entry_line(e) for e in confirmed)]
            sections.append("\n".join(lines))
        if unverified:
            lines = [
                _UNVERIFIED_HEADER,
                *(cls._format_entry_line(e) for e in unverified),
            ]
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    def _to_entry(
        self,
        item: RetrievedMemoryItem,
        *,
        verification_required: bool,
    ) -> ContextMemoryEntry:
        """Convert a validated RetrievedMemoryItem into a ContextMemoryEntry."""
        assert item.doubt_check is not None
        mem = item.memory
        entry = ContextMemoryEntry(
            memory_id=mem.memory_id,
            fact=mem.fact,
            slot_key=mem.slot_key,
            domain=mem.domain,
            source=mem.source,
            source_trust=mem.source_trust,
            effective_confidence=item.effective_confidence,
            final_score=item.final_score,
            reference_timestamp=self._reference_timestamp(mem),
            verification_required=verification_required,
            doubt_action=item.doubt_check.action,
            estimated_tokens=0,
        )
        entry_tokens = self.token_counter.count_tokens(self._format_entry_line(entry))
        return entry.model_copy(update={"estimated_tokens": entry_tokens})

    def build(
        self,
        query: str,
        retrieval_result: RetrievalResult | None,
        *,
        task_domain: str | None = None,
        max_tokens: int | None = None,
        safety_margin_tokens: int | None = None,
        include_verification_section: bool | None = None,
        max_unverified_items: int | None = None,
    ) -> BuiltContext:
        """Build a safe, deduplicated, budget-bounded context from RetrievalResult."""
        budget = self.default_max_tokens if max_tokens is None else max_tokens
        margin = (
            self.safety_margin_tokens
            if safety_margin_tokens is None
            else safety_margin_tokens
        )
        use_verification = (
            self.include_verification_section
            if include_verification_section is None
            else include_verification_section
        )
        unverified_cap = (
            self.max_unverified_items
            if max_unverified_items is None
            else max_unverified_items
        )

        if budget < 0:
            raise ValueError(f"max_tokens must be >= 0, got {budget!r}.")
        if margin < 0:
            raise ValueError(f"safety_margin_tokens must be >= 0, got {margin!r}.")
        if unverified_cap < 0:
            raise ValueError(
                f"max_unverified_items must be >= 0, got {unverified_cap!r}."
            )

        effective_budget = max(0, budget - margin)

        if retrieval_result is None:
            return BuiltContext(
                query=query,
                task_domain=task_domain,
                context_text="",
                included_confirmed=[],
                included_unverified=[],
                excluded_items=[],
                estimated_tokens=0,
                token_budget=budget,
                safety_margin_tokens=margin,
                effective_token_budget=effective_budget,
                truncated=False,
                explanation="No retrieval result provided; built empty context.",
            )

        if not isinstance(retrieval_result, RetrievalResult):
            raise TypeError(
                f"retrieval_result must be RetrievalResult or None, got {type(retrieval_result).__name__}."
            )

        if (
            not isinstance(retrieval_result.selected_memories, list)
            or not isinstance(retrieval_result.verification_required, list)
            or not isinstance(retrieval_result.blocked_memories, list)
        ):
            raise ValueError(
                "Malformed RetrievalResult: memory collections must be lists."
            )

        resolved_task_domain = (
            task_domain
            if task_domain is not None
            else retrieval_result.resolved_task_domain
        )

        excluded_items: list[ContextExclusionRecord] = []

        # Record blocked memories explicitly as excluded; never admit them.
        for blocked in retrieval_result.blocked_memories:
            mem_id, slot_key, domain = self._safe_exclusion_metadata(blocked)
            gate_reason = getattr(
                getattr(blocked, "gate_decision", None),
                "reason",
                "Blocked by TaskRelevanceGate.",
            )
            excluded_items.append(
                ContextExclusionRecord(
                    memory_id=mem_id,
                    slot_key=slot_key,
                    domain=domain,
                    exclusion_reason=ContextExclusionReason.BLOCKED_BY_TASK_GATE,
                    details=str(gate_reason),
                )
            )

        confirmed_candidates: list[RetrievedMemoryItem] = []
        unverified_candidates: list[RetrievedMemoryItem] = []

        def _triage_pool(
            items: list[RetrievedMemoryItem], *, is_confirmed_pool: bool
        ) -> None:
            for raw_item in items:
                is_valid, err_msg = self._validate_item(raw_item)
                mem_id, slot_key, domain = self._safe_exclusion_metadata(raw_item)
                if not is_valid:
                    excluded_items.append(
                        ContextExclusionRecord(
                            memory_id=mem_id,
                            slot_key=slot_key,
                            domain=domain,
                            exclusion_reason=ContextExclusionReason.INVALID_ENTRY,
                            details=err_msg,
                        )
                    )
                    continue

                if raw_item.memory.status != MemoryStatus.ACTIVE:
                    excluded_items.append(
                        ContextExclusionRecord(
                            memory_id=mem_id,
                            slot_key=slot_key,
                            domain=domain,
                            exclusion_reason=ContextExclusionReason.INACTIVE_STATUS,
                            details=f"Memory status is {raw_item.memory.status.value!r}, expected 'active'.",
                        )
                    )
                    continue

                if raw_item.gate_decision.allowed is not True:
                    excluded_items.append(
                        ContextExclusionRecord(
                            memory_id=mem_id,
                            slot_key=slot_key,
                            domain=domain,
                            exclusion_reason=ContextExclusionReason.BLOCKED_BY_TASK_GATE,
                            details=raw_item.gate_decision.reason,
                        )
                    )
                    continue

                assert raw_item.doubt_check is not None
                if (
                    is_confirmed_pool
                    and not raw_item.memory.verification_required
                    and raw_item.doubt_check.action == DoubtAction.USE_DIRECTLY
                ):
                    confirmed_candidates.append(raw_item)
                else:
                    # Never promote VERIFY_BEFORE_USE or verification_required items into Confirmed Context.
                    unverified_candidates.append(raw_item)

        _triage_pool(retrieval_result.selected_memories, is_confirmed_pool=True)
        _triage_pool(retrieval_result.verification_required, is_confirmed_pool=False)

        sort_key = lambda entry: (
            -entry.final_score,
            -entry.effective_confidence,
            entry.memory.memory_id,
        )
        confirmed_candidates.sort(key=sort_key)
        unverified_candidates.sort(key=sort_key)

        seen_ids: set[str] = set()
        seen_facts: set[str] = set()

        def _is_duplicate(mem: Memory) -> tuple[bool, str]:
            if mem.memory_id in seen_ids:
                return True, f"Duplicate memory_id {mem.memory_id!r}."
            if self.deduplicate_facts:
                norm = _normalize_fact_key(mem.fact)
                if norm in seen_facts:
                    return True, "Duplicate normalized fact content."
            return False, ""

        def _mark_seen(mem: Memory) -> None:
            seen_ids.add(mem.memory_id)
            if self.deduplicate_facts:
                seen_facts.add(_normalize_fact_key(mem.fact))

        included_confirmed: list[ContextMemoryEntry] = []
        included_unverified: list[ContextMemoryEntry] = []
        truncated = False

        # 1. Prioritize confirmed memories within the effective token budget.
        for item in confirmed_candidates:
            dup, dup_reason = _is_duplicate(item.memory)
            if dup:
                excluded_items.append(
                    ContextExclusionRecord(
                        memory_id=item.memory.memory_id,
                        slot_key=item.memory.slot_key,
                        domain=item.memory.domain,
                        exclusion_reason=ContextExclusionReason.DUPLICATE_MEMORY,
                        details=dup_reason,
                    )
                )
                continue

            entry = self._to_entry(item, verification_required=False)
            candidate_text = self._render_context(
                [*included_confirmed, entry], included_unverified
            )
            if self.token_counter.count_tokens(candidate_text) <= effective_budget:
                included_confirmed.append(entry)
                _mark_seen(item.memory)
            else:
                truncated = True
                excluded_items.append(
                    ContextExclusionRecord(
                        memory_id=item.memory.memory_id,
                        slot_key=item.memory.slot_key,
                        domain=item.memory.domain,
                        exclusion_reason=ContextExclusionReason.TOKEN_BUDGET_EXCEEDED,
                        details=(
                            f"Adding confirmed entry exceeds effective token budget "
                            f"({effective_budget})."
                        ),
                    )
                )

        # 2. Allocate remaining budget to unverified memories (labelled separately).
        for item in unverified_candidates:
            dup, dup_reason = _is_duplicate(item.memory)
            if dup:
                excluded_items.append(
                    ContextExclusionRecord(
                        memory_id=item.memory.memory_id,
                        slot_key=item.memory.slot_key,
                        domain=item.memory.domain,
                        exclusion_reason=ContextExclusionReason.DUPLICATE_MEMORY,
                        details=dup_reason,
                    )
                )
                continue

            if not use_verification:
                excluded_items.append(
                    ContextExclusionRecord(
                        memory_id=item.memory.memory_id,
                        slot_key=item.memory.slot_key,
                        domain=item.memory.domain,
                        exclusion_reason=ContextExclusionReason.VERIFICATION_DISABLED,
                        details="Verification section is disabled.",
                    )
                )
                continue

            if len(included_unverified) >= unverified_cap:
                truncated = True
                excluded_items.append(
                    ContextExclusionRecord(
                        memory_id=item.memory.memory_id,
                        slot_key=item.memory.slot_key,
                        domain=item.memory.domain,
                        exclusion_reason=ContextExclusionReason.MAX_UNVERIFIED_LIMIT,
                        details=f"Reached max_unverified_items limit ({unverified_cap}).",
                    )
                )
                continue

            entry = self._to_entry(item, verification_required=True)
            candidate_text = self._render_context(
                included_confirmed, [*included_unverified, entry]
            )
            if self.token_counter.count_tokens(candidate_text) <= effective_budget:
                included_unverified.append(entry)
                _mark_seen(item.memory)
            else:
                truncated = True
                excluded_items.append(
                    ContextExclusionRecord(
                        memory_id=item.memory.memory_id,
                        slot_key=item.memory.slot_key,
                        domain=item.memory.domain,
                        exclusion_reason=ContextExclusionReason.TOKEN_BUDGET_EXCEEDED,
                        details=(
                            f"Adding unverified entry exceeds effective token budget "
                            f"({effective_budget})."
                        ),
                    )
                )

        context_text = self._render_context(included_confirmed, included_unverified)
        estimated_tokens = self.token_counter.count_tokens(context_text)

        explanation = (
            f"Built context with {len(included_confirmed)} confirmed and "
            f"{len(included_unverified)} unverified memory item(s), "
            f"excluded {len(excluded_items)} item(s) "
            f"({estimated_tokens}/{effective_budget} effective tokens, budget={budget})."
        )

        return BuiltContext(
            query=query,
            task_domain=resolved_task_domain,
            context_text=context_text,
            included_confirmed=included_confirmed,
            included_unverified=included_unverified,
            excluded_items=excluded_items,
            estimated_tokens=estimated_tokens,
            token_budget=budget,
            safety_margin_tokens=margin,
            effective_token_budget=effective_budget,
            truncated=truncated,
            explanation=explanation,
        )
