"""FastAPI entrypoint exposing TP-MLE memory ingestion, retrieval, lifecycle, and audit endpoints.

Run (Windows PowerShell, from the repo root):
    $env:PYTHONPATH = "src;."
    uvicorn api.main:app --reload
Docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import os
from typing import Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from tp_mle.engine import LifecycleEngine, build_lifecycle_engine
from tp_mle.models.schemas import MemoryStatus

app = FastAPI(title="TP-MLE", description="Temporal-Provenance aware Memory Lifecycle Engine")


@lru_cache(maxsize=1)
def get_engine() -> LifecycleEngine:
    """One engine per process; models load lazily on first ingest/retrieve.

    TP_MLE_MOCK_MODELS=1 -> lightweight offline demo models (no torch / downloads).
    """
    if os.environ.get("TP_MLE_MOCK_MODELS") == "1":
        from evaluation.backends import EvaluationMockEmbeddingBackend, EvaluationMockNLIBackend

        return build_lifecycle_engine(
            embedding_backend=EvaluationMockEmbeddingBackend(),
            nli_backend=EvaluationMockNLIBackend(),
        )
    return build_lifecycle_engine()


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=1)
    source: str = "user"
    timestamp: datetime | None = None


class ContextRequest(BaseModel):
    query: str = Field(..., min_length=1)
    task_domain: str | None = None
    top_k: int = Field(5, ge=1, le=50)
    max_tokens: int | None = Field(None, ge=1)
    risk_level: float = Field(0.50, ge=0.0, le=1.0)
    cost_of_checking: float = Field(0.25, ge=0.0, le=1.0)
    current_time: datetime | None = None


class CheckRequest(BaseModel):
    source: str = "user"
    at: datetime | None = None


class RefuteRequest(CheckRequest):
    conflict_id: str | None = None


class ResolveRequest(CheckRequest):
    winning_memory_id: str


def _call(fn, *args, **kwargs) -> Any:
    """Map engine validation errors (unknown id, wrong state) to HTTP 400."""
    try:
        return fn(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/memories/ingest")
def ingest(req: IngestRequest, engine: LifecycleEngine = Depends(get_engine)):
    return _call(engine.ingest, req.text, source=req.source, timestamp=req.timestamp)


@app.post("/context")
def build_context(req: ContextRequest, engine: LifecycleEngine = Depends(get_engine)):
    return _call(
        engine.retrieve_context,
        req.query,
        task_domain=req.task_domain,
        top_k=req.top_k,
        max_tokens=req.max_tokens,
        risk_level=req.risk_level,
        cost_of_checking=req.cost_of_checking,
        current_time=req.current_time,
    )


@app.get("/memories")
def list_memories(status: MemoryStatus | None = None, engine: LifecycleEngine = Depends(get_engine)):
    return engine.store.list_memories(status)


@app.get("/memories/{memory_id}")
def get_memory(memory_id: str, engine: LifecycleEngine = Depends(get_engine)):
    mem = engine.store.get_memory_by_id(memory_id)
    if mem is None:
        raise HTTPException(status_code=404, detail=f"Memory {memory_id!r} not found.")
    return mem


@app.post("/memories/{memory_id}/confirm")
def confirm(memory_id: str, req: CheckRequest, engine: LifecycleEngine = Depends(get_engine)):
    return _call(engine.confirm_memory, memory_id, source=req.source, confirmed_at=req.at)


@app.post("/memories/{memory_id}/refute")
def refute(memory_id: str, req: RefuteRequest, engine: LifecycleEngine = Depends(get_engine)):
    return _call(
        engine.refute_memory, memory_id, conflict_id=req.conflict_id, source=req.source, refuted_at=req.at
    )


@app.post("/memories/{memory_id}/refresh")
def refresh(memory_id: str, req: CheckRequest, engine: LifecycleEngine = Depends(get_engine)):
    return _call(engine.refresh_verification, memory_id, verified_at=req.at)


@app.get("/conflicts")
def conflicts(engine: LifecycleEngine = Depends(get_engine)):
    return engine.get_unresolved_conflicts()


@app.post("/conflicts/{conflict_id}/resolve")
def resolve(conflict_id: str, req: ResolveRequest, engine: LifecycleEngine = Depends(get_engine)):
    return _call(
        engine.resolve_conflict, conflict_id, req.winning_memory_id, source=req.source, resolved_at=req.at
    )


@app.get("/learning")
def learning(engine: LifecycleEngine = Depends(get_engine)):
    """Learned source trust and per-category half-lives (learn-from-checks)."""
    return engine.learned_parameters()


@app.get("/audit/lifecycle")
def lifecycle_audit(limit: int = 50, engine: LifecycleEngine = Depends(get_engine)):
    return engine.lifecycle_audit_logger.store.list_recent(limit)


@app.get("/audit/retrieval")
def retrieval_audit(limit: int = 50, engine: LifecycleEngine = Depends(get_engine)):
    return engine.retrieval_audit_logger.list_recent_records(limit)
