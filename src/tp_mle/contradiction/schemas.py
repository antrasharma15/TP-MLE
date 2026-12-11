"""Pydantic schemas for NLI-based contradiction detection in TP-MLE."""

from enum import Enum

from pydantic import BaseModel, Field


class NLIRelation(str, Enum):
    """Natural Language Inference relationship labels."""

    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"


class NLIScores(BaseModel):
    """Normalized NLI probability distribution across the three labels."""

    entailment: float = Field(..., ge=0.0, le=1.0)
    contradiction: float = Field(..., ge=0.0, le=1.0)
    neutral: float = Field(..., ge=0.0, le=1.0)


class NLIPrediction(BaseModel):
    """Raw NLI backend prediction pairing the top label with class probabilities."""

    relation: NLIRelation
    scores: NLIScores


class ContradictionCheckResult(BaseModel):
    """Structured comparison result between one existing memory and a new memory."""

    candidate_memory_id: str
    candidate_fact: str
    candidate_slot_key: str
    candidate_confidence: float = Field(..., ge=0.0, le=1.0)
    new_memory_id: str
    new_fact: str
    relation: NLIRelation
    scores: NLIScores
    explanation: str


class ContradictionReport(BaseModel):
    """Aggregated contradiction-detection results for one incoming memory."""

    new_memory_id: str
    slot_key: str
    checked_count: int = Field(..., ge=0)
    has_contradiction: bool
    results: list[ContradictionCheckResult] = Field(default_factory=list)
    contradictions: list[ContradictionCheckResult] = Field(default_factory=list)
    entailments: list[ContradictionCheckResult] = Field(default_factory=list)
    neutrals: list[ContradictionCheckResult] = Field(default_factory=list)
