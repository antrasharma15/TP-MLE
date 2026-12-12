"""Pydantic data models for TP-MLE memory records."""

from datetime import datetime, timezone
from enum import Enum
import uuid

from pydantic import BaseModel, Field


class MemoryStatus(str, Enum):
    """Lifecycle states for a stored memory in TP-MLE."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    SUPPRESSED = "suppressed"


class MemoryPolarity(str, Enum):
    """Polarity of a factual claim (positive assertion vs negated claim)."""

    POSITIVE = "positive"
    NEGATIVE = "negative"


class Memory(BaseModel):
    """Structured representation of a single long-term memory record."""

    memory_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        min_length=1,
        description="Unique identifier for the memory record.",
    )
    fact: str = Field(
        ...,
        min_length=1,
        description="Atomic factual statement extracted from an interaction.",
    )
    slot_key: str = Field(
        ...,
        min_length=1,
        description="Canonical attribute key for grouping related facts (e.g., 'user.tech_stack').",
    )
    domain: str = Field(
        default="general",
        min_length=1,
        description="Task or knowledge domain associated with the memory.",
    )
    source: str = Field(
        ...,
        min_length=1,
        description="Provenance of the memory (e.g., 'user', 'tool', 'agent_inference').",
    )
    source_trust: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Reliability score of the memory source in [0.0, 1.0].",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Current belief/confidence score for the memory in [0.0, 1.0].",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="UTC timestamp when the memory was originally created/recorded.",
    )
    last_verified_at: datetime | None = Field(
        default=None,
        description="UTC timestamp of the most recent explicit verification, if any.",
    )
    verification_required: bool = Field(
        default=False,
        description="Whether this memory requires verification (e.g., due to an unresolved conflict).",
    )
    status: MemoryStatus = Field(
        default=MemoryStatus.ACTIVE,
        description="Current lifecycle status of the memory.",
    )
    polarity: MemoryPolarity = Field(
        default=MemoryPolarity.POSITIVE,
        description="Whether the extracted fact is a positive or negative assertion.",
    )
    canonical_slot_key: str | None = Field(
        default=None,
        description="Underlying subject-attribute slot key preserved across polarity.",
    )
    canonical_domain: str | None = Field(
        default=None,
        description="Underlying semantic domain preserved across polarity.",
    )
    entity_mentions: list[str] = Field(
        default_factory=list,
        description="Canonicalized entity/value mentions associated with this fact.",
    )
    sense_tags: list[str] = Field(
        default_factory=list,
        description="Conservative disambiguation sense tags (e.g., 'tech:rust', 'non_tech:rust').",
    )


class MemoryConflict(BaseModel):
    """Pairwise conflict record linking two active contradicting memories."""

    conflict_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        min_length=1,
    )
    existing_memory_id: str
    new_memory_id: str
    slot_key: str
    contradiction_score: float = Field(..., ge=0.0, le=1.0)
    status: str = Field(default="unresolved", pattern="^(unresolved|resolved)$")
    winning_memory_id: str | None = None
    resolution_reason: str | None = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    resolved_at: datetime | None = None
