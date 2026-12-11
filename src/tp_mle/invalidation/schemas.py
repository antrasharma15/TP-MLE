"""Pydantic schemas for experimental tempered Bayesian invalidation in TP-MLE."""

from pydantic import BaseModel, Field

from tp_mle.contradiction.schemas import NLIRelation


class BayesianUpdateResult(BaseModel):
    """Structured output from evaluating a contradiction via Bayesian updating.

    Note: This represents an experimental tempered Bayesian confidence update
    whose mathematical assumptions require empirical validation.
    """

    existing_memory_id: str
    new_memory_id: str
    relation: NLIRelation
    prior_confidence: float = Field(..., ge=0.0, le=1.0)
    source_reliability: float = Field(..., ge=0.0, le=1.0)
    contradiction_probability: float = Field(..., ge=0.0, le=1.0)
    updated_confidence: float = Field(..., ge=0.0, le=1.0)
    confidence_change: float = Field(..., ge=-1.0, le=1.0)
    superseding_threshold: float = Field(..., ge=0.0, le=1.0)
    eligible_for_superseding: bool
    explanation: str
