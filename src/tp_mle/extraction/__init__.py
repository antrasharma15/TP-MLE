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

__all__ = [
    "BaseFactExtractor",
    "DEFAULT_SOURCE_TRUST",
    "ExtractedFact",
    "ExtractionRule",
    "FactExtractor",
    "MemorySource",
    "RuleBasedFactExtractor",
    "get_source_trust",
    "validate_source",
]
