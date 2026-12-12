"""Task-relevance gating to prevent unrelated memories from leaking into prompts."""

from collections.abc import Mapping, Sequence
import math
import re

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
        if memory.slot_key.strip().lower() != "user.preferred_language":
            return False

        memory_entities = {m.lower() for m in _TECH_ENTITIES_RE.findall(memory.fact)}
        query_entities = {q.lower() for q in _TECH_ENTITIES_RE.findall(query)}

        # If the query specifies target tech(s) and none overlap the preference,
        # require stronger task relevance before admitting the preference.
        if memory_entities and query_entities and memory_entities.isdisjoint(query_entities):
            return True
        return False

    def evaluate(
        self,
        *,
        memory: Memory,
        query: str,
        relevance_score: float,
        effective_confidence: float,
        task_domain: str | None = None,
    ) -> TaskGateDecision:
        """Evaluate confidence floor, domain compatibility, slot/entity fit, and relevance."""
        rel = _validate_unit_float(relevance_score, "relevance_score")
        conf = _validate_unit_float(effective_confidence, "effective_confidence")
        resolved_domain = self.infer_task_domain(query, task_domain)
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
        if domain_ok and not entity_mismatch:
            required_rel = self.min_task_relevance
            context_note = "compatible domain"
        elif entity_mismatch:
            required_rel = max(
                self.min_task_relevance, self.cross_domain_relevance_threshold
            )
            context_note = "slot/entity mismatch with query target technology"
        else:
            required_rel = self.cross_domain_relevance_threshold
            context_note = (
                f"cross-domain memory ({memory.domain!r} vs task {resolved_domain!r})"
            )

        if rel < required_rel:
            return TaskGateDecision(
                allowed=False,
                domain_compatible=domain_ok,
                task_relevance=rel,
                effective_confidence=conf,
                reason=(
                    f"Blocked ({context_note}): task relevance ({rel:.4f}) is below "
                    f"threshold ({required_rel:.2f})."
                ),
            )

        return TaskGateDecision(
            allowed=True,
            domain_compatible=domain_ok,
            task_relevance=rel,
            effective_confidence=conf,
            reason=(
                f"Allowed ({context_note}): relevance={rel:.4f} >= {required_rel:.2f}, "
                f"effective_confidence={conf:.4f} >= {self.min_confidence:.2f}."
            ),
        )
