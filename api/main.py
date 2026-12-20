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
import re
import secrets
from typing import Any
import urllib.error

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from tp_mle.config import TPMLESettings, configure_hf_cache
from tp_mle.contradiction.nli_backend import HuggingFaceNLIBackend
from tp_mle.engine import LifecycleEngine, build_lifecycle_engine
from tp_mle.llm import OllamaClient, generate_answer
from tp_mle.models.schemas import MemoryStatus
from tp_mle.storage.vector_store import SentenceTransformerEmbeddingBackend

_USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,20}$")
_MOCK = os.environ.get("TP_MLE_MOCK_MODELS") == "1"


@lru_cache(maxsize=1)
def get_settings() -> TPMLESettings:
    cfg = TPMLESettings.from_env()
    # Mock demo mode stays deterministic and offline: rule-based extraction.
    return cfg.model_copy(update={"fact_extractor": "rule"}) if _MOCK else cfg


@lru_cache(maxsize=1)
def _shared_backends():
    """Models are loaded once per process and shared by every user's engine."""
    cfg = get_settings()
    if _MOCK:  # TP_MLE_MOCK_MODELS=1 -> lightweight offline demo models (no torch / downloads)
        from evaluation.backends import EvaluationMockEmbeddingBackend, EvaluationMockNLIBackend

        return EvaluationMockEmbeddingBackend(), EvaluationMockNLIBackend()
    cache = configure_hf_cache(cfg.hf_cache_dir)
    return (
        SentenceTransformerEmbeddingBackend(
            model_id=cfg.embedding_model, device=cfg.model_device,
            cache_folder=cache, local_files_only=cfg.local_files_only,
        ),
        HuggingFaceNLIBackend(
            model_id=cfg.nli_model, device=cfg.model_device,
            cache_dir=cache, local_files_only=cfg.local_files_only,
        ),
    )


# ponytail: one SQLite file + one Chroma collection per user, cached up to 64 engines;
# move to a user_id column + connection pool if there are thousands of users.
@lru_cache(maxsize=64)
def _engine_for(user_id: str) -> LifecycleEngine:
    cfg = get_settings()
    if user_id != "default":
        db = cfg.sqlite_db_path
        cfg = cfg.model_copy(update={
            "sqlite_db_path": db.with_name(f"{db.stem}__{user_id}{db.suffix}"),
            "chroma_collection_name": f"{cfg.chroma_collection_name[:40]}__{user_id}",
        })
    embed, nli = _shared_backends()
    return build_lifecycle_engine(cfg, embedding_backend=embed, nli_backend=nli)


def get_engine(x_user_id: str = Header("default", description="Tenant/user whose memory to use.")) -> LifecycleEngine:
    """Each user (X-User-Id header) gets a fully separate memory store."""
    if not _USER_ID_RE.fullmatch(x_user_id):
        raise HTTPException(status_code=400, detail="X-User-Id must be 1-20 characters: letters, digits, _ or -.")
    return _engine_for(x_user_id)


def require_api_key(request: Request, x_api_key: str | None = Header(None)) -> None:
    """If TP_MLE_API_KEY is set, every endpoint except /health needs header X-API-Key."""
    expected = get_settings().api_key
    if not expected or request.url.path == "/health":
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


app = FastAPI(
    title="TP-MLE",
    description="Temporal-Provenance aware Memory Lifecycle Engine",
    dependencies=[Depends(require_api_key)],
)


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


@app.post("/answer")
def answer(req: ContextRequest, engine: LifecycleEngine = Depends(get_engine)):
    """Build the memory context, then let the local LLM (Ollama) answer from it."""
    wf = _call(
        engine.retrieve_context,
        req.query,
        task_domain=req.task_domain,
        top_k=req.top_k,
        max_tokens=req.max_tokens,
        risk_level=req.risk_level,
        cost_of_checking=req.cost_of_checking,
        current_time=req.current_time,
    )
    cfg = get_settings()
    try:
        text = generate_answer(OllamaClient(cfg.ollama_url, cfg.ollama_model), req.query, wf.built_context)
    except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"LLM not reachable ({exc}). Start Ollama and run: ollama pull {cfg.ollama_model}",
        ) from exc
    ctx = wf.built_context
    return {
        "answer": text,
        "confirmed_memories": [e.fact for e in ctx.included_confirmed],
        "unverified_memories": [e.fact for e in ctx.included_unverified],
        "audit_id": wf.audit_record.audit_id,
    }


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
