"""Task-relevance gating to prevent unrelated memories from leaking into prompts."""

from collections.abc import Mapping, Sequence
import math
import re

from tp_mle.extraction.semantics import (
    detect_polysemous_senses,
    extract_entity_mentions,
)
from tp_mle.models.schemas import Memory
from tp_mle.retrieval.schemas import TaskGateDecision

DEFAULT_MIN_CONFIDENCE = 0.20
DEFAULT_MIN_TASK_RELEVANCE = 0.25
DEFAULT_CROSS_DOMAIN_RELEVANCE_THRESHOLD = 0.55

DEFAULT_COMPATIBLE_DOMAINS: dict[str, set[str]] = {
    "engineering": {
        "engineering",
        "technology_stack",
        "project",
        "project_status",
        "preferences",
        "work_preferences",
        "general",
    },
    "technology_stack": {
        "technology_stack",
        "engineering",
        "project",
        "project_status",
        "preferences",
        "work_preferences",
        "general",
    },
    "preferences": {
        "preferences",
        "work_preferences",
        "engineering",
        "technology_stack",
        "general",
    },
    "work_preferences": {
        "work_preferences",
        "preferences",
        "engineering",
        "technology_stack",
        "general",
    },
    "project": {
        "project",
        "project_status",
        "temporary_deadline",
        "engineering",
        "technology_stack",
        "team",
        "general",
    },
    "project_status": {
        "project_status",
        "project",
        "temporary_deadline",
        "engineering",
        "technology_stack",
        "team",
        "general",
    },
    "team": {"team", "project", "project_status", "general"},
    "network": {"network", "network_config", "general"},
    "personal": {"personal", "stable_preferences", "general"},
    "stable_preferences": {"stable_preferences", "personal", "general"},
}

_TASK_DOMAIN_CUES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:angular|react|vue|svelte|fastapi|django|flask|python|kotlin|"
            r"typescript|javascript|sqlite|postgres(?:ql)?|chromadb|redis|api|"
            r"component|code|backend|frontend|database|bug|test)\b",
            re.IGNORECASE,
        ),
        "engineering",
    ),
    (
        re.compile(
            r"\b(?:team\s+lead|tech\s+lead|manager|colleague|email\s+to)\b",
            re.IGNORECASE,
        ),
        "team",
    ),
    (
        re.compile(r"\b(?:ping|packet\s+drops?|latency|router|gateway|failover|\bip\b)", re.IGNORECASE),
        "network",
    ),
    (
        re.compile(
            r"\b(?:deadline|due\s+date|milestone|sprint|release|project\s+status)\b",
            re.IGNORECASE,
        ),
        "project",
    ),
)

_TECH_ENTITIES_RE = re.compile(
    r"\b(?:python|kotlin|java|typescript|javascript|rust|go|c\+\+|"
    r"angular|react|vue|svelte|fastapi|django|flask|sqlite|postgres(?:ql)?|redis)\b",
    re.IGNORECASE,
)


def _validate_unit_float(value: float, name: str) -> float:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}.")
    return float(value)


class TaskRelevanceGate:
    """Evaluates whether a candidate memory fits the active task without cross-domain leakage."""

    def __init__(
        self,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        min_task_relevance: float = DEFAULT_MIN_TASK_RELEVANCE,
        cross_domain_relevance_threshold: float = DEFAULT_CROSS_DOMAIN_RELEVANCE_THRESHOLD,
        compatible_domains: Mapping[str, Sequence[str] | set[str]] | None = None,
    ) -> None:
        self.min_confidence = _validate_unit_float(min_confidence, "min_confidence")
        self.min_task_relevance = _validate_unit_float(
            min_task_relevance, "min_task_relevance"
        )
        self.cross_domain_relevance_threshold = _validate_unit_float(
            cross_domain_relevance_threshold, "cross_domain_relevance_threshold"
        )

        source_map = (
            DEFAULT_COMPATIBLE_DOMAINS
            if compatible_domains is None
            else compatible_domains
        )
        self.compatible_domains: dict[str, set[str]] = {
            k.strip().lower(): {item.strip().lower() for item in v}
            for k, v in source_map.items()
        }

    @staticmethod
    def infer_task_domain(query: str, explicit_task_domain: str | None = None) -> str | None:
        """Use explicit task_domain if given, otherwise infer lightly from query cues."""
        if explicit_task_domain is not None and explicit_task_domain.strip():
            return explicit_task_domain.strip().lower()

        for pattern, domain in _TASK_DOMAIN_CUES:
            if pattern.search(query):
                return domain
        return None

    def is_domain_compatible(
        self, memory_domain: str, task_domain: str | None
    ) -> bool:
        """Check broad domain compatibility without discarding 'general'."""
        if task_domain is None:
            return True

        mem_dom = memory_domain.strip().lower()
        task_dom = task_domain.strip().lower()
        if mem_dom == task_dom or mem_dom == "general" or task_dom == "general":
            return True

        allowed = self.compatible_domains.get(task_dom, {task_dom, "general"})
        return mem_dom in allowed

    @staticmethod
    def _has_slot_entity_mismatch(memory: Memory, query: str) -> bool:
        """Detect when a preference/tech slot explicitly names a different target stack."""
        effective_slot = (memory.canonical_slot_key or memory.slot_key).strip().lower()
        if effective_slot != "user.preferred_language":
            return False

        memory_entities = set(
            memory.entity_mentions
            or extract_entity_mentions(memory.fact, slot_key=effective_slot)
        )
        if not memory_entities:
            memory_entities = {m.lower() for m in _TECH_ENTITIES_RE.findall(memory.fact)}

        query_entities = set(extract_entity_mentions(query, slot_key=effective_slot))
        if not query_entities:
            query_entities = {q.lower() for q in _TECH_ENTITIES_RE.findall(query)}

        # If the query specifies target tech(s) and none overlap the preference,
        # require stronger task relevance before admitting the preference.
        if memory_entities and query_entities and memory_entities.isdisjoint(query_entities):
            return True
        return False

    @staticmethod
    def _has_polysemous_sense_mismatch(
        memory: Memory, query: str, resolved_domain: str | None
    ) -> bool:
        """Flag general.fact memories whose explicit non-tech sense conflicts with a tech query."""
        if memory.slot_key != "general.fact" or memory.canonical_slot_key is not None:
            return False

        mem_senses = (
            list(memory.sense_tags)
            if memory.sense_tags
            else detect_polysemous_senses(memory.fact)
        )
        non_tech_terms = {
            tag.split(":", 1)[1]
            for tag in mem_senses
            if tag.startswith("non_tech:")
        }
        if not non_tech_terms:
            return False

        query_slot_hint = "project.tech_stack" if resolved_domain == "engineering" else None
        query_senses = detect_polysemous_senses(query, slot_key=query_slot_hint)
        tech_query_terms = {
            tag.split(":", 1)[1]
            for tag in query_senses
            if tag.startswith("tech:")
        }
        return not non_tech_terms.isdisjoint(tech_query_terms)

    def evaluate(
        self,
        *,
        memory: Memory,
        query: str,
        relevance_score: float,
        effective_confidence: float,
        task_domain: str | None = None,
        semantic_score: float | None = None,
        keyword_score: float | None = None,
    ) -> TaskGateDecision:
        """Evaluate confidence floor, domain compatibility, slot/entity fit, and relevance."""
        rel = _validate_unit_float(relevance_score, "relevance_score")
        conf = _validate_unit_float(effective_confidence, "effective_confidence")
        sem = (
            _validate_unit_float(semantic_score, "semantic_score")
            if semantic_score is not None
            else None
        )
        kw = (
            _validate_unit_float(keyword_score, "keyword_score")
            if keyword_score is not None
            else None
        )
        resolved_domain = self.infer_task_domain(query, task_domain)
        mem_dom = memory.domain.strip().lower()
        domain_ok = self.is_domain_compatible(memory.domain, resolved_domain)

        if conf < self.min_confidence:
            return TaskGateDecision(
                allowed=False,
                domain_compatible=domain_ok,
                task_relevance=rel,
                effective_confidence=conf,
                reason=(
                    f"Blocked: effective confidence ({conf:.4f}) is below floor "
                    f"({self.min_confidence:.2f})."
                ),
            )

        entity_mismatch = self._has_slot_entity_mismatch(memory, query)
        polysemy_mismatch = self._has_polysemous_sense_mismatch(
            memory, query, resolved_domain
        )
        if domain_ok and not entity_mismatch and not polysemy_mismatch:
            required_rel = self.min_task_relevance
            context_note = "compatible domain"
            # Use the strongest relevance signal, except for general-domain facts
            # during a specific task (keeps e.g. "I study microbiology" out of a
            # coding task). With no specific task (open personal questions), long
            # free-form chat facts would otherwise be under-scored by the blend.
            open_question = resolved_domain in (None, "general")
            if mem_dom != "general" or open_question:
                signals = [rel]
                if sem is not None:
                    signals.append(sem)
                if kw is not None:
                    signals.append(kw)
                effective_rel = max(signals)
            else:
                effective_rel = rel
        elif polysemy_mismatch:
            required_rel = max(
                self.min_task_relevance, self.cross_domain_relevance_threshold
            )
            effective_rel = rel
            context_note = "polysemous non-tech sense mismatch with query"
        elif entity_mismatch:
            required_rel = max(
                self.min_task_relevance, self.cross_domain_relevance_threshold
            )
            effective_rel = rel
            context_note = "slot/entity mismatch with query target technology"
        else:
            required_rel = self.cross_domain_relevance_threshold
            effective_rel = rel
            context_note = (
                f"cross-domain memory ({memory.domain!r} vs task {resolved_domain!r})"
            )

        if effective_rel < required_rel:
            return TaskGateDecision(
                allowed=False,
                domain_compatible=domain_ok,
                task_relevance=rel,
                effective_confidence=conf,
                reason=(
                    f"Blocked ({context_note}): task relevance ({effective_rel:.4f}) is below "
                    f"threshold ({required_rel:.2f})."
                ),
            )

        return TaskGateDecision(
            allowed=True,
            domain_compatible=domain_ok,
            task_relevance=rel,
            effective_confidence=conf,
            reason=(
                f"Allowed ({context_note}): effective_relevance={effective_rel:.4f} "
                f"(blended={rel:.4f}) >= {required_rel:.2f}, "
                f"effective_confidence={conf:.4f} >= {self.min_confidence:.2f}."
            ),
        )
