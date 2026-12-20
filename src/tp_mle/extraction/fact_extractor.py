"""Deterministic, modular fact extraction for TP-MLE.

Extraction identifies *candidate* factual statements from natural-language input;
it does not verify whether a statement is objectively true.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import re

from tp_mle.extraction.provenance import MemorySource, get_source_trust, validate_source
from tp_mle.extraction.semantics import (
    detect_polysemous_senses,
    extract_entity_mentions,
)
from tp_mle.models.schemas import Memory, MemoryPolarity, MemoryStatus

_DEFAULT_SLOT_KEY = "general.fact"
_DEFAULT_DOMAIN = "general"

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|[\n;]+")
_CLAUSE_CONJUNCTION_RE = re.compile(r"(,?\s+\b(?:and|but)\b\s+)", re.IGNORECASE)

_QUESTION_START_RE = re.compile(
    r"^(?:who|what|when|where|why|how|which|whose|whom|"
    r"is|are|was|were|do|does|did|can|could|will|would|should|"
    r"have|has|had|may|might)\b",
    re.IGNORECASE,
)

_COMMAND_START_RE = re.compile(
    r"^(?:please|let's|lets|help(?:\s+me)?|tell(?:\s+me)?|show(?:\s+me)?|"
    r"give(?:\s+me)?|write|create|build|make|generate|explain|summarize|"
    r"update|delete|remove|add|check|run|find|list|draft|send|fix|"
    r"refactor|implement|open|stop|start|forget|answer|translate|convert|"
    r"do\s+not|don't|never)\b",
    re.IGNORECASE,
)

_INDIRECT_INSTRUCTION_RE = re.compile(
    r"^(?:(?:i|we)\s+(?:want|need|would\s+like|ask|am\s+asking|are\s+asking)\s+you\s+to\b|"
    r"(?:i'd|we'd)\s+like\s+you\s+to\b|"
    r"you\s+(?:should|must|ought\s+to|need\s+to|have\s+to|can|could)\b)",
    re.IGNORECASE,
)

_SENTENCE_CONDITIONAL_RE = re.compile(
    r"^(?:if|suppose|imagine|assuming|what\s+if|in\s+case|hypothetically|"
    r"pretend|unless|let's\s+say|lets\s+say)\b",
    re.IGNORECASE,
)

_CLAUSE_HYPOTHETICAL_RE = re.compile(
    r"^(?:if|suppose|imagine|assuming|what\s+if|in\s+case|hypothetically|"
    r"pretend|unless|maybe|perhaps|let's\s+say|lets\s+say)\b"
    r"|\b(?:maybe|perhaps|might|could\s+possibly|would\s+(?:be|use|switch|move|migrate)|"
    r"if\s+we|if\s+the|if\s+you|what\s+if)\b",
    re.IGNORECASE,
)

_FILLER_RE = re.compile(
    r"^(?:(?:ok|okay|sure|alright|well|hi|hello|hey),?\s+)?"
    r"(?:hi(?:\s+there)?|hello(?:\s+there)?|hey(?:\s+there)?|yo|"
    r"good\s+(?:morning|afternoon|evening|night)(?:\s+everyone)?|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+(?:very\s+much|so\s+much))?|thx|"
    r"ok|okay|k|sure|got\s+it|sounds\s+good(?:\s+to\s+me)?|"
    r"cool|great|nice|awesome|bye|goodbye|see\s+you(?:\s+later)?|"
    r"have\s+a\s+(?:nice|good|great)\s+day|"
    r"yes|no|yeah|yep|nope|alright|sorry|hmm+|uh+|oh+|wow|"
    r"never\s+mind|nevermind)[.!]*$",
    re.IGNORECASE,
)

_FINITE_VERB_PATTERN = (
    r"(?:doesn't|don't|didn't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|"
    r"can't|couldn't|won't|wouldn't|shouldn't|"
    r"am|is|are|was|were|has|have|had|does|do|did|"
    r"use|uses|used|support|supports|supported|"
    r"move|moved|switch|switched|migrate|migrated|"
    r"stop|stops|stopped|quit|quits|drop|dropped|"
    r"prefer|prefers|preferred|like|likes|liked|love|loves|dislike|dislikes|"
    r"work|works|worked|live|lives|lived|run|runs|ran|"
    r"connect|connects|connected|store|stores|stored|"
    r"include|includes|included|provide|provides|provided|"
    r"require|requires|required|handle|handles|handled|"
    r"manage|manages|managed|contain|contains|contained|"
    r"own|owns|lead|leads|plan|plans|stay|stays)"
)

_CLAUSE_VERB_RE = re.compile(rf"\b{_FINITE_VERB_PATTERN}\b", re.IGNORECASE)
_VERB_PHRASE_START_RE = re.compile(
    rf"^(?:(?:does|do|did|is|are|was|were|has|have|had)\s+not\s+|"
    rf"(?:doesn't|don't|didn't|isn't|aren't|wasn't|weren't|hasn't|haven't)\s+|"
    rf"{_FINITE_VERB_PATTERN}\b)",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\bnot\b|n['’]t\b|\b(?:never|no\s+longer|stopped\s+using|quit\s+using|dropped\s+using|neither|nor)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractionRule:
    """Maps a regex pattern to a canonical slot_key and domain."""

    pattern: re.Pattern[str]
    slot_key: str
    domain: str


_DEFAULT_RULES: tuple[ExtractionRule, ...] = (
    ExtractionRule(
        # Network operations (NOC): which IP / gateway / link is currently serving traffic.
        pattern=re.compile(
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:primary|backup|failover)\s+(?:link|ip|gateway|route)\b",
            re.IGNORECASE,
        ),
        slot_key="network.active_ip",
        domain="network",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:react|angular|vue|svelte|next\.?js|frontend|ui\s+framework)\b",
            re.IGNORECASE,
        ),
        slot_key="project.frontend_framework",
        domain="engineering",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:fastapi|django|flask|express|spring\s+boot|backend|api\s+framework)\b",
            re.IGNORECASE,
        ),
        slot_key="project.backend_framework",
        domain="engineering",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:sqlite|postgres(?:ql)?|mysql|mongodb|chromadb|redis|database|vector\s+store)\b",
            re.IGNORECASE,
        ),
        slot_key="project.database",
        domain="engineering",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:prefer|prefers|like|likes|favorite|favourite)\b.*\b(?:python|kotlin|java|typescript|javascript|rust|go|c\+\+|swift|ruby)\b"
            r"|\b(?:python|kotlin|java|typescript|javascript|rust|go|c\+\+|swift|ruby)\b.*\b(?:prefer|preference|favorite|favourite)\b"
            r"|\bpreferred\s+language\s+(?:is\s+)?(?:python|kotlin|java|typescript|javascript|rust|go|c\+\+|swift|ruby)\b",
            re.IGNORECASE,
        ),
        slot_key="user.preferred_language",
        domain="preferences",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:tech\s+stack|stack|built\s+with|written\s+in|app\s+uses|project\s+uses|moved\s+to|switched\s+to|migrated\s+to)\b",
            re.IGNORECASE,
        ),
        slot_key="project.tech_stack",
        domain="engineering",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:team\s+lead|tech\s+lead|engineering\s+manager|manager)\b",
            re.IGNORECASE,
        ),
        slot_key="team.lead",
        domain="team",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:my\s+role\s+is|i\s+work\s+as|i\s+am\s+a|i'm\s+a)\b",
            re.IGNORECASE,
        ),
        slot_key="user.role",
        domain="profile",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:i\s+live\s+in|home\s+city|based\s+in|located\s+in|my\s+city\s+is)\b",
            re.IGNORECASE,
        ),
        slot_key="user.location",
        domain="personal",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:my\s+name\s+is|i\s+am\s+called)\b",
            re.IGNORECASE,
        ),
        slot_key="user.name",
        domain="personal",
    ),
    ExtractionRule(
        pattern=re.compile(
            r"\b(?:deadline|due\s+date|release\s+date|launch\s+date)\b",
            re.IGNORECASE,
        ),
        slot_key="project.deadline",
        domain="project",
    ),
)


@dataclass(frozen=True)
class ExtractedFact:
    """Intermediate extracted candidate fact before provenance is attached."""

    fact: str
    slot_key: str
    domain: str
    polarity: MemoryPolarity = MemoryPolarity.POSITIVE
    canonical_slot_key: str | None = None
    canonical_domain: str | None = None
    entity_mentions: tuple[str, ...] = ()
    sense_tags: tuple[str, ...] = ()


class BaseFactExtractor(ABC):
    """Abstract interface allowing extraction backends (rules, NLP, LLM) to be swapped."""

    @abstractmethod
    def extract(self, text: str) -> list[ExtractedFact]:
        """Extract candidate atomic facts with slot keys and domains from raw text."""


class RuleBasedFactExtractor(BaseFactExtractor):
    """Deterministic rule-based fact extractor for natural-language text."""

    def __init__(self, rules: tuple[ExtractionRule, ...] | None = None) -> None:
        self.rules = rules if rules is not None else _DEFAULT_RULES

    @staticmethod
    def _clean_text(text: str) -> str:
        """Collapse repeated whitespace while keeping punctuation intact."""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _is_non_factual(text: str, *, check_sentence_conditional: bool = False) -> bool:
        """Return True for questions, commands, indirect instructions, hypotheticals, or filler."""
        cleaned = text.strip()
        if not cleaned:
            return True

        stripped_no_punct = cleaned.rstrip(".!?").strip()
        if not stripped_no_punct:
            return True

        if _FILLER_RE.match(cleaned):
            return True

        if cleaned.endswith("?") or _QUESTION_START_RE.match(stripped_no_punct):
            return True

        if _COMMAND_START_RE.match(stripped_no_punct):
            return True

        if _INDIRECT_INSTRUCTION_RE.match(stripped_no_punct):
            return True

        if check_sentence_conditional and _SENTENCE_CONDITIONAL_RE.match(
            stripped_no_punct
        ):
            return True

        if not check_sentence_conditional and _CLAUSE_HYPOTHETICAL_RE.search(
            stripped_no_punct
        ):
            return True

        return False

    @staticmethod
    def _looks_like_independent_clause(clause: str) -> bool:
        """Check whether a clause has its own subject and verb."""
        stripped = clause.strip().rstrip(".!?")
        words = stripped.split()
        if len(words) < 3 or _VERB_PHRASE_START_RE.match(stripped):
            return False
        return bool(_CLAUSE_VERB_RE.search(stripped))

    @staticmethod
    def _looks_like_verb_phrase(segment: str) -> bool:
        """Check whether a segment starts with a finite verb and includes a complement."""
        stripped = segment.strip().rstrip(".!?")
        words = stripped.split()
        return len(words) >= 2 and bool(_VERB_PHRASE_START_RE.match(stripped))

    @staticmethod
    def _extract_subject(clause: str) -> str:
        """Extract the leading subject phrase appearing before the first finite verb."""
        match = _CLAUSE_VERB_RE.search(clause)
        if match is None:
            return ""
        return clause[: match.start()].strip(" ,")

    def _split_clauses(self, sentence: str) -> list[str]:
        """Split compound clauses while preserving subject and coordinated objects."""
        tokens = _CLAUSE_CONJUNCTION_RE.split(sentence.strip())
        if len(tokens) <= 1:
            return [sentence.strip()]

        clauses: list[str] = [tokens[0].strip(" ,")]
        current_subject = self._extract_subject(clauses[0])

        for idx in range(1, len(tokens), 2):
            conjunction = tokens[idx]
            segment = tokens[idx + 1].strip(" ,") if idx + 1 < len(tokens) else ""
            if not segment:
                continue

            if self._looks_like_independent_clause(segment):
                clauses.append(segment)
                current_subject = self._extract_subject(segment)
            elif current_subject and self._looks_like_verb_phrase(segment):
                clauses.append(f"{current_subject} {segment}")
            else:
                clauses[-1] = f"{clauses[-1]}{conjunction}{segment}"

        return [c.strip() for c in clauses if c.strip()]

    def _is_factual_clause(self, clause: str) -> bool:
        """Verify a candidate clause is a declarative factual statement."""
        if self._is_non_factual(clause, check_sentence_conditional=False):
            return False

        words = clause.strip().rstrip(".!?").split()
        if len(words) >= 3:
            return True

        return len(words) == 2 and bool(_CLAUSE_VERB_RE.search(clause))

    @staticmethod
    def _has_negation(clause: str) -> bool:
        """Return True if the clause expresses negation."""
        return bool(_NEGATION_RE.search(clause))

    def _match_underlying_rule(self, clause: str) -> tuple[str | None, str | None]:
        """Return underlying (slot_key, domain) from rules even if clause is negated."""
        for rule in self.rules:
            if rule.pattern.search(clause):
                return rule.slot_key, rule.domain
        return None, None

    def _classify_clause(self, clause: str) -> tuple[str, str]:
        """Assign (slot_key, domain), preventing negated clauses from positive slot mapping."""
        if self._has_negation(clause):
            return _DEFAULT_SLOT_KEY, _DEFAULT_DOMAIN

        matched_slot, matched_domain = self._match_underlying_rule(clause)
        if matched_slot is not None and matched_domain is not None:
            return matched_slot, matched_domain
        return _DEFAULT_SLOT_KEY, _DEFAULT_DOMAIN

    @staticmethod
    def _format_fact(clause: str) -> str:
        """Normalize trailing punctuation without altering wording."""
        fact = clause.strip().rstrip(".!")
        return f"{fact}."

    def extract(self, text: str) -> list[ExtractedFact]:
        """Extract candidate atomic facts from a natural-language string."""
        normalized = self._clean_text(text)
        if not normalized:
            return []

        extracted: list[ExtractedFact] = []
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(normalized) if s.strip()]

        for sentence in sentences:
            if self._is_non_factual(sentence, check_sentence_conditional=True):
                continue

            for clause in self._split_clauses(sentence):
                if not self._is_factual_clause(clause):
                    continue
                is_negated = self._has_negation(clause)
                underlying_slot, underlying_domain = self._match_underlying_rule(clause)
                if is_negated:
                    slot_key, domain = _DEFAULT_SLOT_KEY, _DEFAULT_DOMAIN
                    polarity = MemoryPolarity.NEGATIVE
                    canonical_slot = underlying_slot
                    canonical_domain = underlying_domain
                else:
                    slot_key = underlying_slot or _DEFAULT_SLOT_KEY
                    domain = underlying_domain or _DEFAULT_DOMAIN
                    polarity = MemoryPolarity.POSITIVE
                    canonical_slot = underlying_slot
                    canonical_domain = underlying_domain

                formatted = self._format_fact(clause)
                sense_slot_hint = canonical_slot or slot_key
                sense_tags = tuple(
                    detect_polysemous_senses(formatted, slot_key=sense_slot_hint)
                )
                entities = tuple(
                    extract_entity_mentions(
                        formatted,
                        slot_key=sense_slot_hint,
                        sense_tags=list(sense_tags),
                    )
                )
                extracted.append(
                    ExtractedFact(
                        fact=formatted,
                        slot_key=slot_key,
                        domain=domain,
                        polarity=polarity,
                        canonical_slot_key=canonical_slot,
                        canonical_domain=canonical_domain,
                        entity_mentions=entities,
                        sense_tags=sense_tags,
                    )
                )

        return extracted


class FactExtractor:
    """Pipeline combining a replaceable extraction backend with source provenance."""

    def __init__(
        self,
        backend: BaseFactExtractor | None = None,
        trust_weights: Mapping[MemorySource | str, float] | None = None,
    ) -> None:
        self.backend: BaseFactExtractor = (
            backend if backend is not None else RuleBasedFactExtractor()
        )
        self.trust_weights = trust_weights

    def extract_memories(
        self,
        text: str,
        source: MemorySource | str = MemorySource.USER,
        timestamp: datetime | None = None,
    ) -> list[Memory]:
        """Extract candidate facts and wrap them as Memory records with provenance."""
        normalized_source = validate_source(source)
        source_trust = get_source_trust(normalized_source, self.trust_weights)
        recorded_at = timestamp if timestamp is not None else datetime.now(timezone.utc)

        candidate_facts = self.backend.extract(text)
        return [
            Memory(
                fact=item.fact,
                slot_key=item.slot_key,
                domain=item.domain,
                source=normalized_source.value,
                source_trust=source_trust,
                confidence=source_trust,
                timestamp=recorded_at,
                status=MemoryStatus.ACTIVE,
                polarity=getattr(item, "polarity", MemoryPolarity.POSITIVE),
                canonical_slot_key=getattr(item, "canonical_slot_key", None),
                canonical_domain=getattr(item, "canonical_domain", None),
                entity_mentions=list(getattr(item, "entity_mentions", ())),
                sense_tags=list(getattr(item, "sense_tags", ())),
            )
            for item in candidate_facts
        ]
