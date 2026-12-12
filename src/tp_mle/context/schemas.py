"""Pydantic schemas for Module 7: Context Builder and Audit Logger."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from tp_mle.retrieval.schemas import DoubtAction


class ContextExclusionReason(str, Enum):
    """Reasons why a candidate memory was excluded from LLM context."""

    BLOCKED_BY_TASK_GATE = "blocked_by_task_gate"
    INACTIVE_STATUS = "inactive_status"
    INVALID_ENTRY = "invalid_entry"
    DUPLICATE_MEMORY = "duplicate_memory"
    VERIFICATION_DISABLED = "verification_disabled"
    MAX_UNVERIFIED_LIMIT = "max_unverified_limit"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"


class ContextMemoryEntry(BaseModel):
    """Single memory entry admitted into the rendered LLM prompt context."""

    memory_id: str
    fact: str
    slot_key: str
    domain: str
    source: str
    source_trust: float = Field(..., ge=0.0, le=1.0)
    effective_confidence: float = Field(..., ge=0.0, le=1.0)
    final_score: float = Field(..., ge=0.0, le=1.0)
    reference_timestamp: datetime
    verification_required: bool
    doubt_action: DoubtAction
    estimated_tokens: int = Field(..., ge=0)


class ContextExclusionRecord(BaseModel):
    """Trace record explaining why a candidate memory did not enter context."""

    memory_id: str
    slot_key: str | None = None
    domain: str | None = None
    exclusion_reason: ContextExclusionReason
    details: str


class BuiltContext(BaseModel):
    """Structured and rendered prompt context produced by ContextBuilder."""

    query: str
    task_domain: str | None = None
    context_text: str
    included_confirmed: list[ContextMemoryEntry] = Field(default_factory=list)
    included_unverified: list[ContextMemoryEntry] = Field(default_factory=list)
    excluded_items: list[ContextExclusionRecord] = Field(default_factory=list)
    estimated_tokens: int = Field(..., ge=0)
    token_budget: int = Field(..., ge=0)
    safety_margin_tokens: int = Field(..., ge=0)
    effective_token_budget: int = Field(..., ge=0)
    truncated: bool = False
    explanation: str


class AuditMemoryTrace(BaseModel):
    """Privacy-conscious per-memory audit trace (omits raw fact text)."""

    memory_id: str
    slot_key: str
    domain: str
    source: str
    source_trust: float = Field(..., ge=0.0, le=1.0)
    semantic_score: float = Field(..., ge=0.0, le=1.0)
    keyword_score: float = Field(..., ge=0.0, le=1.0)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    effective_confidence: float = Field(..., ge=0.0, le=1.0)
    final_score: float = Field(..., ge=0.0, le=1.0)
    gate_allowed: bool
    gate_reason: str
    doubt_action: DoubtAction | None = None
    context_decision: str
    decision_reason: str


class AuditLogRecord(BaseModel):
    """Traceable, privacy-conscious audit record of one retrieval/context event."""

    audit_id: str
    timestamp: datetime
    query_hash: str
    query_hash_algorithm: str
    query_char_length: int = Field(..., ge=0)
    query_word_count: int = Field(..., ge=0)
    query_preview: str | None = None
    task_domain: str | None = None
    total_candidates: int = Field(..., ge=0)
    retrieved_memory_ids: list[str] = Field(default_factory=list)
    selected_memory_ids: list[str] = Field(default_factory=list)
    verification_required_ids: list[str] = Field(default_factory=list)
    blocked_memory_ids: list[str] = Field(default_factory=list)
    context_included_ids: list[str] = Field(default_factory=list)
    context_excluded_ids: list[str] = Field(default_factory=list)
    memory_traces: list[AuditMemoryTrace] = Field(default_factory=list)
    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    persisted: bool = False
    persistence_error: str | None = None
