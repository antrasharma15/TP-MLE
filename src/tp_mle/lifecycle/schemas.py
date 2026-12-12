"""Pydantic schemas for Module 8: LifecycleEngine orchestration and lifecycle audit."""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

from tp_mle.context.schemas import AuditLogRecord, BuiltContext
from tp_mle.contradiction.schemas import ContradictionReport, NLIRelation, NLIScores
from tp_mle.invalidation.schemas import BayesianUpdateResult
from tp_mle.models.schemas import Memory, MemoryConflict, MemoryStatus
from tp_mle.retrieval.schemas import RetrievalResult


class MemoryUpdateAction(str, Enum):
    """Outcome classification for one extracted candidate memory during ingest."""

    INSERTED_ACTIVE = "inserted_active"
    INSERTED_SUPPRESSED = "inserted_suppressed"
    CONFLICT_CONFIDENCE_UPDATED = "conflict_confidence_updated"
    EXISTING_SUPERSEDED = "existing_superseded"
    DUPLICATE_REVERIFIED = "duplicate_reverified"
    DUPLICATE_IGNORED = "duplicate_ignored"
    DUPLICATE_CONTRADICTION_SKIPPED = "duplicate_contradiction_skipped"


class ConfidenceChangeRecord(BaseModel):
    """Audit record of a persisted confidence or status change on a memory."""

    memory_id: str
    previous_confidence: float = Field(..., ge=0.0, le=1.0)
    new_confidence: float = Field(..., ge=0.0, le=1.0)
    previous_status: MemoryStatus
    new_status: MemoryStatus
    previous_verification_required: bool
    new_verification_required: bool
    reason: str


class ContradictionTrace(BaseModel):
    """Privacy-conscious NLI contradiction trace (omits raw fact text)."""

    existing_memory_id: str
    new_memory_id: str
    slot_key: str
    relation: NLIRelation
    scores: NLIScores


class LifecycleAuditRecord(BaseModel):
    """Privacy-conscious audit log entry for memory lifecycle mutations."""

    audit_id: str
    timestamp: datetime
    event_type: str
    input_hash: str | None = None
    input_hash_algorithm: str | None = None
    source: str | None = None
    extracted_count: int = Field(default=0, ge=0)
    affected_memory_ids: list[str] = Field(default_factory=list)
    inserted_memory_ids: list[str] = Field(default_factory=list)
    superseded_memory_ids: list[str] = Field(default_factory=list)
    suppressed_memory_ids: list[str] = Field(default_factory=list)
    conflict_ids: list[str] = Field(default_factory=list)
    contradiction_traces: list[ContradictionTrace] = Field(default_factory=list)
    confidence_changes: list[ConfidenceChangeRecord] = Field(default_factory=list)
    vector_synced: bool = True
    vector_sync_error: str | None = None
    notes: str = ""
    persisted: bool = False
    persistence_error: str | None = None


class CandidateLifecycleOutcome(BaseModel):
    """Detailed lifecycle result for a single extracted candidate memory."""

    new_memory: Memory
    action: MemoryUpdateAction
    superseded_memory_ids: list[str] = Field(default_factory=list)
    updated_confidence_memory_ids: list[str] = Field(default_factory=list)
    verification_required_ids: list[str] = Field(default_factory=list)
    created_conflicts: list[MemoryConflict] = Field(default_factory=list)
    contradiction_report: ContradictionReport | None = None
    bayesian_results: list[BayesianUpdateResult] = Field(default_factory=list)
    details: str


class IngestResult(BaseModel):
    """Aggregate result returned by LifecycleEngine.ingest()."""

    source: str
    extracted_count: int = Field(..., ge=0)
    outcomes: list[CandidateLifecycleOutcome] = Field(default_factory=list)
    vector_synced: bool
    vector_sync_error: str | None = None
    audit_record: LifecycleAuditRecord


class ConflictResolutionResult(BaseModel):
    """Structured result of explicit conflict resolution or confirmation."""

    conflict_id: str | None = None
    winning_memory: Memory
    superseded_memory: Memory | None = None
    previous_winning_confidence: float = Field(..., ge=0.0, le=1.0)
    updated_winning_confidence: float = Field(..., ge=0.0, le=1.0)
    vector_synced: bool
    vector_sync_error: str | None = None
    audit_record: LifecycleAuditRecord
    explanation: str


class RetrievalWorkflowResult(BaseModel):
    """Combined output of LifecycleEngine.retrieve_context()."""

    retrieval_result: RetrievalResult
    built_context: BuiltContext
    audit_record: AuditLogRecord
