"""Source provenance definitions and configurable trust weights for TP-MLE."""

from collections.abc import Mapping
from enum import Enum


class MemorySource(str, Enum):
    """Supported provenance origins for extracted candidate facts."""

    USER = "user"
    TOOL = "tool"
    AGENT_INFERENCE = "agent_inference"


DEFAULT_SOURCE_TRUST: dict[MemorySource, float] = {
    MemorySource.USER: 0.90,
    MemorySource.TOOL: 0.95,
    MemorySource.AGENT_INFERENCE: 0.50,
}


def validate_source(source: MemorySource | str) -> MemorySource:
    """Validate and normalize a source string or enum to MemorySource."""
    if isinstance(source, MemorySource):
        return source
    try:
        return MemorySource(source.strip().lower())
    except ValueError as exc:
        allowed = ", ".join(item.value for item in MemorySource)
        raise ValueError(
            f"Unsupported memory source {source!r}. Expected one of: {allowed}."
        ) from exc


def get_source_trust(
    source: MemorySource | str,
    trust_weights: Mapping[MemorySource | str, float] | None = None,
) -> float:
    """Return the configured trust score in [0.0, 1.0] for a memory source."""
    normalized_source = validate_source(source)

    if trust_weights is not None:
        resolved_weights: dict[MemorySource, float] = {}
        for key, weight in trust_weights.items():
            resolved_key = validate_source(key)
            if not 0.0 <= weight <= 1.0:
                raise ValueError(
                    f"Source trust for {resolved_key.value!r} must be in [0.0, 1.0], got {weight}."
                )
            resolved_weights[resolved_key] = float(weight)

        if normalized_source in resolved_weights:
            return resolved_weights[normalized_source]

    return DEFAULT_SOURCE_TRUST[normalized_source]
