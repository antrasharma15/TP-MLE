"""Pydantic schemas for dynamic temporal confidence decay in TP-MLE."""

from datetime import datetime

from pydantic import BaseModel, Field


class TemporalDecayResult(BaseModel):
    """Structured output of a read-only temporal confidence decay calculation."""

    memory_id: str
    domain: str
    decay_category: str
    original_confidence: float = Field(..., ge=0.0, le=1.0)
    effective_confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_drop: float = Field(..., ge=-1.0, le=1.0)
    half_life_days: float = Field(..., gt=0.0)
    decay_alpha: float = Field(..., gt=0.0)
    decay_beta: float = Field(..., gt=0.0)
    reference_timestamp: datetime | None
    evaluation_timestamp: datetime
    elapsed_days: float = Field(..., ge=0.0)
    explanation: str
