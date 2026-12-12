"""Contradiction detector comparing incoming memories against active slot peers."""

from tp_mle.contradiction.nli_backend import BaseNLIBackend, HuggingFaceNLIBackend
from tp_mle.contradiction.schemas import (
    ContradictionCheckResult,
    ContradictionReport,
    NLIPrediction,
    NLIRelation,
)
from tp_mle.contradiction.slot_policy import SlotPolicyRegistry
from tp_mle.models.schemas import Memory
from tp_mle.storage.sqlite_store import SQLiteMemoryStore


class ContradictionDetector:
    """Detects NLI relationships between a new memory and active same-slot memories.

    This component is read-only with respect to memory persistence: it reports
    entailment, contradiction, or neutral classifications without mutating memory
    statuses or confidence values.
    """

    def __init__(
        self,
        store: SQLiteMemoryStore,
        nli_backend: BaseNLIBackend | None = None,
        *,
        slot_policy: SlotPolicyRegistry | None = None,
    ) -> None:
        self.store = store
        self.nli_backend: BaseNLIBackend = (
            nli_backend if nli_backend is not None else HuggingFaceNLIBackend()
        )
        self.slot_policy = (
            slot_policy if slot_policy is not None else SlotPolicyRegistry()
        )

    @staticmethod
    def _build_explanation(
        existing_memory: Memory,
        prediction: NLIPrediction,
    ) -> str:
        """Build a concise human-readable explanation for an NLI classification."""
        scores = prediction.scores
        score_summary = (
            f"contradiction={scores.contradiction:.2f}, "
            f"entailment={scores.entailment:.2f}, "
            f"neutral={scores.neutral:.2f}"
        )

        if prediction.relation == NLIRelation.CONTRADICTION:
            return (
                f"New fact contradicts active memory '{existing_memory.memory_id}' "
                f"on slot '{existing_memory.slot_key}' ({score_summary})."
            )
        if prediction.relation == NLIRelation.ENTAILMENT:
            return (
                f"New fact aligns with (entails) active memory '{existing_memory.memory_id}' "
                f"on slot '{existing_memory.slot_key}' ({score_summary})."
            )
        return (
            f"New fact is neutral/unrelated relative to active memory "
            f"'{existing_memory.memory_id}' on slot '{existing_memory.slot_key}' "
            f"({score_summary})."
        )

    def compare(
        self,
        existing_memory: Memory,
        new_memory: Memory,
    ) -> ContradictionCheckResult:
        """Compare one existing memory against a new memory using the NLI backend."""
        prediction = self.nli_backend.predict(
            premise=existing_memory.fact,
            hypothesis=new_memory.fact,
        )
        return ContradictionCheckResult(
            candidate_memory_id=existing_memory.memory_id,
            candidate_fact=existing_memory.fact,
            candidate_slot_key=existing_memory.slot_key,
            candidate_confidence=existing_memory.confidence,
            new_memory_id=new_memory.memory_id,
            new_fact=new_memory.fact,
            relation=prediction.relation,
            scores=prediction.scores,
            explanation=self._build_explanation(existing_memory, prediction),
        )

    def detect(self, new_memory: Memory) -> ContradictionReport:
        """Check new_memory against eligible active memories sharing its canonical slot."""
        effective_slot = new_memory.canonical_slot_key or new_memory.slot_key
        if hasattr(self.store, "list_active_contradiction_candidates"):
            active_same_slot = self.store.list_active_contradiction_candidates(
                effective_slot
            )
        else:
            active_same_slot = self.store.list_active_memories_by_slot_key(
                effective_slot
            )
        candidates = [
            candidate
            for candidate in active_same_slot
            if candidate.memory_id != new_memory.memory_id
            and self.slot_policy.should_compare(candidate, new_memory)
        ]

        results: list[ContradictionCheckResult] = []
        contradictions: list[ContradictionCheckResult] = []
        entailments: list[ContradictionCheckResult] = []
        neutrals: list[ContradictionCheckResult] = []

        for candidate in candidates:
            check_result = self.compare(candidate, new_memory)
            results.append(check_result)
            if check_result.relation == NLIRelation.CONTRADICTION:
                contradictions.append(check_result)
            elif check_result.relation == NLIRelation.ENTAILMENT:
                entailments.append(check_result)
            else:
                neutrals.append(check_result)

        return ContradictionReport(
            new_memory_id=new_memory.memory_id,
            slot_key=new_memory.slot_key,
            checked_count=len(results),
            has_contradiction=bool(contradictions),
            results=results,
            contradictions=contradictions,
            entailments=entailments,
            neutrals=neutrals,
        )
