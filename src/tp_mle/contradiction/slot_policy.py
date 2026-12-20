"""Slot cardinality (EXCLUSIVE vs COEXISTING) policy for contradiction comparison."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

from tp_mle.extraction.semantics import extract_entity_mentions, has_exclusivity_cue
from tp_mle.models.schemas import Memory, MemoryPolarity


class SlotCardinality(str, Enum):
    """Defines whether multiple distinct active values in a slot conflict or coexist."""

    EXCLUSIVE = "exclusive"
    COEXISTING = "coexisting"


DEFAULT_SLOT_CARDINALITIES: dict[str, SlotCardinality] = {
    "project.frontend_framework": SlotCardinality.EXCLUSIVE,
    "network.active_ip": SlotCardinality.EXCLUSIVE,
    "project.backend_framework": SlotCardinality.EXCLUSIVE,
    "project.database": SlotCardinality.EXCLUSIVE,
    "project.tech_stack": SlotCardinality.EXCLUSIVE,
    "project.deadline": SlotCardinality.EXCLUSIVE,
    "project.status": SlotCardinality.EXCLUSIVE,
    "team.lead": SlotCardinality.EXCLUSIVE,
    "user.location": SlotCardinality.EXCLUSIVE,
    "user.role": SlotCardinality.EXCLUSIVE,
    "user.name": SlotCardinality.EXCLUSIVE,
    "user.preferred_language": SlotCardinality.COEXISTING,
    "user.hobbies": SlotCardinality.COEXISTING,
    "user.skills": SlotCardinality.COEXISTING,
    "general.fact": SlotCardinality.COEXISTING,
}


class SlotPolicyRegistry:
    """Determines whether an existing/incoming memory pair is eligible for NLI checking.

    Unregistered or unknown slot keys safely default to COEXISTING so unrelated
    statements are not falsely treated as mutually exclusive.
    """

    def __init__(
        self,
        cardinalities: Mapping[str, SlotCardinality | str] | None = None,
        *,
        default_cardinality: SlotCardinality = SlotCardinality.COEXISTING,
    ) -> None:
        source = DEFAULT_SLOT_CARDINALITIES if cardinalities is None else cardinalities
        self._cardinalities: dict[str, SlotCardinality] = {
            k.strip().lower(): SlotCardinality(v) for k, v in source.items()
        }
        self.default_cardinality = SlotCardinality(default_cardinality)

    def get_cardinality(self, slot_key: str) -> SlotCardinality:
        """Return configured cardinality for `slot_key`, defaulting to COEXISTING."""
        return self._cardinalities.get(slot_key.strip().lower(), self.default_cardinality)

    @staticmethod
    def _effective_slot(memory: Memory) -> str:
        return (memory.canonical_slot_key or memory.slot_key).strip().lower()

    @staticmethod
    def _effective_entities(memory: Memory) -> set[str]:
        if memory.entity_mentions:
            return {e.strip().lower() for e in memory.entity_mentions if e.strip()}
        slot_hint = memory.canonical_slot_key or memory.slot_key
        return set(
            extract_entity_mentions(
                memory.fact,
                slot_key=slot_hint,
                sense_tags=memory.sense_tags or None,
            )
        )

    def should_compare(self, existing: Memory, incoming: Memory) -> bool:
        """Decide whether `(existing, incoming)` should be evaluated by NLI.

        Rules:
            - Negative vs Negative pairs do not invalidate each other directly.
            - Cross-polarity (Positive vs Negative) pairs with disjoint identified
              entities (e.g. 'does not use React' vs 'uses Angular') are skipped.
            - COEXISTING slots allow distinct positive entities unless an explicit
              exclusivity/replacement cue is present; negative claims only challenge
              entity-matching positive memories.
            - EXCLUSIVE slots send competing positive values to NLI.
        """
        e_pol = getattr(existing, "polarity", MemoryPolarity.POSITIVE)
        i_pol = getattr(incoming, "polarity", MemoryPolarity.POSITIVE)

        if e_pol == MemoryPolarity.NEGATIVE and i_pol == MemoryPolarity.NEGATIVE:
            return False

        e_ents = self._effective_entities(existing)
        i_ents = self._effective_entities(incoming)

        slot = self._effective_slot(incoming)
        cardinality = self.get_cardinality(slot)

        # Cross-polarity: compare matching-entity claims. Without entities, only an
        # EXCLUSIVE slot gives the two claims a shared subject; in a COEXISTING slot a
        # bare "No, I don't think so." must not challenge every stored fact.
        if e_pol != i_pol:
            if e_ents and i_ents:
                return not e_ents.isdisjoint(i_ents)
            return cardinality == SlotCardinality.EXCLUSIVE

        # Both POSITIVE
        if cardinality == SlotCardinality.COEXISTING:
            if has_exclusivity_cue(incoming.fact):
                return True
            # Coexisting facts only conflict when they talk about the same entity.
            # Without a shared entity (e.g. two free-form chat sentences in
            # general.fact), NLI "contradiction" is mostly noise and used to
            # supersede valid memories (and made ingest O(n^2) in NLI calls).
            return bool(e_ents and i_ents and not e_ents.isdisjoint(i_ents))

        # EXCLUSIVE slot with both POSITIVE
        return True
