"""Fact and provenance extraction components for TP-MLE."""

from tp_mle.extraction.fact_extractor import (
    BaseFactExtractor,
    ExtractedFact,
    ExtractionRule,
    FactExtractor,
    RuleBasedFactExtractor,
)
from tp_mle.extraction.provenance import (
    DEFAULT_SOURCE_TRUST,
    MemorySource,
    get_source_trust,
    validate_source,
)
from tp_mle.extraction.semantics import (
    DEFAULT_ENTITY_ALIASES,
    canonicalize_entity,
    detect_polysemous_senses,
    extract_entity_mentions,
    has_exclusivity_cue,
)

__all__ = [
    "BaseFactExtractor",
    "DEFAULT_ENTITY_ALIASES",
    "DEFAULT_SOURCE_TRUST",
    "ExtractedFact",
    "ExtractionRule",
    "FactExtractor",
    "MemorySource",
    "RuleBasedFactExtractor",
    "canonicalize_entity",
    "detect_polysemous_senses",
    "extract_entity_mentions",
    "get_source_trust",
    "has_exclusivity_cue",
    "validate_source",
]
