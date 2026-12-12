"""Pydantic schemas for hybrid retrieval, task gating, and doubt checking."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

from tp_mle.decay.schemas import TemporalDecayResult
from tp_mle.models.schemas import Memory


class DoubtAction(str, Enum):
    """Decision outcomes from the experimental doubt-check heuristic."""

    USE_DIRECTLY = "use_directly"
    VERIFY_BEFORE_USE = "verify_before_use"


class RetrievalQuery(BaseModel):
    """Input query and runtime parameters for HybridRetriever."""

    query: str = Field(..., min_length=1)
    task_domain: str | None = Field(
        default=None,
        description="Optional task domain hint for TaskRelevanceGate (not a hard SQL filter).",
    )
    domain: str | None = Field(
        default=None,
        description="Optional hard metadata filter restricting results to one Memory.domain.",
    )
    slot_key: str | None = Field(
        default=None,
        description="Optional hard metadata filter restricting results to one Memory.slot_key.",
    )
    top_k: int = Field(default=5, ge=1)
    risk_level: float = Field(default=0.50, ge=0.0, le=1.0)
    cost_of_checking: float = Field(default=0.25, ge=0.0, le=1.0)
    current_time: datetime | None = None
    confidence_overrides: dict[str, float] = Field(
        default_factory=dict,
        description="Optional unpersisted Module 4 confidence overrides keyed by memory_id.",
    )


class TaskGateDecision(BaseModel):
    """Structured allow/block output from TaskRelevanceGate."""

    allowed: bool
    domain_compatible: bool
    task_relevance: float = Field(..., ge=0.0, le=1.0)
    effective_confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str


class DoubtCheckResult(BaseModel):
    """Structured output from DoubtChecker evaluating (1 - belief) * risk <= cost_of_checking."""

    belief: float = Field(..., ge=0.0, le=1.0)
    risk: float = Field(..., ge=0.0, le=1.0)
    cost_of_checking: float = Field(..., ge=0.0, le=1.0)
    expected_error_cost: float = Field(..., ge=0.0, le=1.0)
    passes_check: bool
    action: DoubtAction
    explanation: str


class RetrievedMemoryItem(BaseModel):
    """Single evaluated memory with hybrid scoring, gate decision, and doubt status."""

    memory: Memory
    semantic_score: float = Field(..., ge=0.0, le=1.0)
    keyword_score: float = Field(..., ge=0.0, le=1.0)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    effective_confidence: float = Field(..., ge=0.0, le=1.0)
    final_score: float = Field(..., ge=0.0, le=1.0)
    decay_result: TemporalDecayResult
    gate_decision: TaskGateDecision
    doubt_check: DoubtCheckResult | None = None


class RetrievalResult(BaseModel):
    """Structured output separating safe, verification-required, and blocked memories."""

    query: str
    resolved_task_domain: str | None = None
    selected_memories: list[RetrievedMemoryItem] = Field(default_factory=list)
    verification_required: list[RetrievedMemoryItem] = Field(default_factory=list)
    blocked_memories: list[RetrievedMemoryItem] = Field(default_factory=list)
    total_candidates: int = Field(..., ge=0)
    explanation: str
