"""Privacy-conscious audit logging and persistence for TP-MLE retrieval & context."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import sqlite3
from typing import Any
import uuid

from tp_mle.context.schemas import (
    AuditLogRecord,
    AuditMemoryTrace,
    BuiltContext,
    ContextExclusionRecord,
)
from tp_mle.models.schemas import Memory
from tp_mle.retrieval.schemas import (
    DoubtCheckResult,
    RetrievalResult,
    RetrievedMemoryItem,
)
from tp_mle.storage.sqlite_store import SQLiteMemoryStore


class BaseAuditStore(ABC):
    """Abstract persistence backend for AuditLogRecord entries."""

    @abstractmethod
    def save(self, record: AuditLogRecord) -> None:
        """Persist a single audit log record."""

    @abstractmethod
    def get_by_id(self, audit_id: str) -> AuditLogRecord | None:
        """Retrieve a persisted audit log record by ID, or None if missing."""

    @abstractmethod
    def list_recent(self, limit: int = 50) -> list[AuditLogRecord]:
        """Return the most recent audit log records, newest first."""


class SQLiteAuditStore(BaseAuditStore):
    """SQLite audit backend managing a dedicated 'audit_logs' table.

    This store never alters or depends on the 'memories' table schema.
    """

    def __init__(self, db_path: str | Path = "data/sqlite/tp_mle.db") -> None:
        self._is_in_memory = str(db_path) == ":memory:"
        self.db_path: str | Path = ":memory:" if self._is_in_memory else Path(db_path)
        self._in_memory_conn: sqlite3.Connection | None = None

        if not self._is_in_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._in_memory_conn = sqlite3.connect(":memory:")
            self._in_memory_conn.row_factory = sqlite3.Row

        self._initialize_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a SQLite connection, committing on success and closing file DBs."""
        if self._is_in_memory:
            assert self._in_memory_conn is not None
            with self._in_memory_conn:
                yield self._in_memory_conn
            return

        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _initialize_db(self) -> None:
        """Create the dedicated audit_logs table and indexes if missing."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    task_domain TEXT,
                    total_candidates INTEGER NOT NULL CHECK (total_candidates >= 0),
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_logs_timestamp ON audit_logs (timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_logs_query_hash ON audit_logs (query_hash)"
            )

    def save(self, record: AuditLogRecord) -> None:
        """Persist an AuditLogRecord into the audit_logs table."""
        ts = SQLiteMemoryStore._format_timestamp(record.timestamp)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    audit_id, timestamp, query_hash, task_domain, total_candidates, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audit_id,
                    ts,
                    record.query_hash,
                    record.task_domain,
                    record.total_candidates,
                    record.model_dump_json(),
                ),
            )

    def get_by_id(self, audit_id: str) -> AuditLogRecord | None:
        """Retrieve an AuditLogRecord by audit_id."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM audit_logs WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
        if row is None:
            return None
        return AuditLogRecord.model_validate_json(row["payload_json"])

    def list_recent(self, limit: int = 50) -> list[AuditLogRecord]:
        """Return up to `limit` most recent AuditLogRecord entries, newest first."""
        if limit <= 0:
            return []
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM audit_logs ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [AuditLogRecord.model_validate_json(row["payload_json"]) for row in rows]

    def close(self) -> None:
        """Close the persistent connection if running in ':memory:' mode."""
        if self._in_memory_conn is not None:
            self._in_memory_conn.close()
            self._in_memory_conn = None


class JsonlAuditStore(BaseAuditStore):
    """Optional append-only JSON Lines audit backend."""

    def __init__(self, log_path: str | Path = "data/logs/audit.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, record: AuditLogRecord) -> None:
        """Append one serialized AuditLogRecord line to the JSONL file."""
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(record.model_dump_json() + "\n")

    def get_by_id(self, audit_id: str) -> AuditLogRecord | None:
        """Scan the JSONL log for a matching audit_id."""
        if not self.log_path.exists():
            return None
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                record = AuditLogRecord.model_validate_json(stripped)
                if record.audit_id == audit_id:
                    return record
        return None

    def list_recent(self, limit: int = 50) -> list[AuditLogRecord]:
        """Return up to `limit` most recent records from the JSONL log, newest first."""
        if limit <= 0 or not self.log_path.exists():
            return []
        records: list[AuditLogRecord] = []
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    records.append(AuditLogRecord.model_validate_json(stripped))
        records.reverse()
        return records[:limit]


class AuditLogger:
    """Builds and persists privacy-conscious retrieval & context audit records.

    Privacy model:
        - Never persists raw Memory.fact strings inside AuditLogRecord.
        - Never persists raw query text by default (`store_raw_query=False`).
        - Prefers HMAC-SHA256 when `hmac_secret` is configured. If no secret
          is supplied, falls back to plain SHA-256 (which, unlike keyed HMAC,
          cannot resist dictionary/rainbow attacks against predictable queries).
    """

    def __init__(
        self,
        store: BaseAuditStore | None = None,
        *,
        hmac_secret: str | bytes | None = None,
        store_raw_query: bool = False,
        raise_on_store_error: bool = False,
    ) -> None:
        if hmac_secret is not None:
            secret_bytes = (
                hmac_secret.encode("utf-8")
                if isinstance(hmac_secret, str)
                else bytes(hmac_secret)
            )
            if not secret_bytes:
                raise ValueError("hmac_secret must not be empty when provided.")
            self._hmac_secret: bytes | None = secret_bytes
        else:
            self._hmac_secret = None

        self.store = store
        self.store_raw_query = store_raw_query
        self.raise_on_store_error = raise_on_store_error

    def _hash_query(self, query: str) -> tuple[str, str]:
        """Return (hex_digest, algorithm_name) for the user query."""
        payload = query.encode("utf-8")
        if self._hmac_secret is not None:
            digest = hmac.new(self._hmac_secret, payload, hashlib.sha256).hexdigest()
            return digest, "hmac-sha256"
        return hashlib.sha256(payload).hexdigest(), "sha256"

    @staticmethod
    def _normalize_timestamp(ts: datetime | None) -> datetime:
        if ts is None:
            return datetime.now(timezone.utc)
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc)

    @staticmethod
    def _build_traces(
        retrieval_result: RetrievalResult | None,
        built_context: BuiltContext | None,
    ) -> tuple[list[str], list[str], list[str], list[str], list[AuditMemoryTrace]]:
        """Extract ID summaries and per-memory decision traces without raw fact text."""
        if retrieval_result is None:
            return [], [], [], [], []

        confirmed_ids = (
            {e.memory_id for e in built_context.included_confirmed}
            if built_context is not None
            else set()
        )
        unverified_ids = (
            {e.memory_id for e in built_context.included_unverified}
            if built_context is not None
            else set()
        )
        exclusion_by_id: dict[str, ContextExclusionRecord] = {}
        if built_context is not None:
            for exc in built_context.excluded_items:
                exclusion_by_id.setdefault(exc.memory_id, exc)

        selected_ids: list[str] = []
        verification_ids: list[str] = []
        blocked_ids: list[str] = []
        retrieved_ids: list[str] = []
        traces: list[AuditMemoryTrace] = []
        seen_trace_ids: set[str] = set()

        def _collect(
            items: list[RetrievedMemoryItem],
            pool_kind: str,
        ) -> None:
            for item in items:
                if not isinstance(item, RetrievedMemoryItem):
                    continue
                mem = getattr(item, "memory", None)
                if not isinstance(mem, Memory):
                    continue
                mem_id = mem.memory_id
                retrieved_ids.append(mem_id)
                if pool_kind == "selected":
                    selected_ids.append(mem_id)
                elif pool_kind == "verification_required":
                    verification_ids.append(mem_id)
                else:
                    blocked_ids.append(mem_id)

                if mem_id in seen_trace_ids:
                    continue
                seen_trace_ids.add(mem_id)

                if mem_id in confirmed_ids:
                    ctx_decision = "included_confirmed"
                    decision_reason = "Admitted into Confirmed Context."
                elif mem_id in unverified_ids:
                    ctx_decision = "included_unverified"
                    decision_reason = "Admitted into Unverified — Confirm Before Use section."
                elif mem_id in exclusion_by_id:
                    ctx_decision = "excluded"
                    excl = exclusion_by_id[mem_id]
                    decision_reason = f"{excl.exclusion_reason.value}: {excl.details}"
                elif pool_kind == "blocked":
                    ctx_decision = "excluded"
                    decision_reason = item.gate_decision.reason
                else:
                    ctx_decision = "not_included"
                    decision_reason = "Not present in BuiltContext."

                doubt_action = (
                    item.doubt_check.action
                    if isinstance(item.doubt_check, DoubtCheckResult)
                    else None
                )
                traces.append(
                    AuditMemoryTrace(
                        memory_id=mem_id,
                        slot_key=mem.slot_key,
                        domain=mem.domain,
                        source=mem.source,
                        source_trust=mem.source_trust,
                        semantic_score=item.semantic_score,
                        keyword_score=item.keyword_score,
                        relevance_score=item.relevance_score,
                        effective_confidence=item.effective_confidence,
                        final_score=item.final_score,
                        gate_allowed=item.gate_decision.allowed,
                        gate_reason=item.gate_decision.reason,
                        doubt_action=doubt_action,
                        context_decision=ctx_decision,
                        decision_reason=decision_reason,
                    )
                )

        if isinstance(retrieval_result.selected_memories, list):
            _collect(retrieval_result.selected_memories, "selected")
        if isinstance(retrieval_result.verification_required, list):
            _collect(retrieval_result.verification_required, "verification_required")
        if isinstance(retrieval_result.blocked_memories, list):
            _collect(retrieval_result.blocked_memories, "blocked")

        return (
            list(dict.fromkeys(retrieved_ids)),
            selected_ids,
            verification_ids,
            blocked_ids,
            traces,
        )

    def log(
        self,
        query: str,
        retrieval_result: RetrievalResult | None,
        built_context: BuiltContext | None,
        *,
        task_domain: str | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
        timestamp: datetime | None = None,
    ) -> AuditLogRecord:
        """Create and optionally persist a privacy-conscious AuditLogRecord."""
        query_hash, hash_algo = self._hash_query(query)
        resolved_task_domain = (
            task_domain
            if task_domain is not None
            else (
                built_context.task_domain
                if built_context is not None
                else (
                    retrieval_result.resolved_task_domain
                    if retrieval_result is not None
                    else None
                )
            )
        )

        (
            retrieved_ids,
            selected_ids,
            verification_ids,
            blocked_ids,
            traces,
        ) = self._build_traces(retrieval_result, built_context)

        included_ids = (
            [e.memory_id for e in built_context.included_confirmed]
            + [e.memory_id for e in built_context.included_unverified]
            if built_context is not None
            else []
        )
        excluded_ids = (
            list(dict.fromkeys(e.memory_id for e in built_context.excluded_items))
            if built_context is not None
            else []
        )

        snapshot = dict(config_snapshot) if config_snapshot is not None else {}
        if built_context is not None:
            snapshot.setdefault("token_budget", built_context.token_budget)
            snapshot.setdefault(
                "safety_margin_tokens", built_context.safety_margin_tokens
            )
            snapshot.setdefault(
                "effective_token_budget", built_context.effective_token_budget
            )
            snapshot.setdefault("estimated_tokens", built_context.estimated_tokens)
            snapshot.setdefault("truncated", built_context.truncated)

        total_candidates = (
            retrieval_result.total_candidates
            if retrieval_result is not None
            else 0
        )

        base_record = AuditLogRecord(
            audit_id=str(uuid.uuid4()),
            timestamp=self._normalize_timestamp(timestamp),
            query_hash=query_hash,
            query_hash_algorithm=hash_algo,
            query_char_length=len(query),
            query_word_count=len(query.split()),
            query_preview=query if self.store_raw_query else None,
            task_domain=resolved_task_domain,
            total_candidates=total_candidates,
            retrieved_memory_ids=retrieved_ids,
            selected_memory_ids=selected_ids,
            verification_required_ids=verification_ids,
            blocked_memory_ids=blocked_ids,
            context_included_ids=included_ids,
            context_excluded_ids=excluded_ids,
            memory_traces=traces,
            config_snapshot=snapshot,
            persisted=False,
            persistence_error=None,
        )

        if self.store is None:
            return base_record.model_copy(
                update={
                    "persisted": False,
                    "persistence_error": "No audit store configured.",
                }
            )

        candidate_persisted = base_record.model_copy(
            update={"persisted": True, "persistence_error": None}
        )
        try:
            self.store.save(candidate_persisted)
        except Exception as exc:
            if self.raise_on_store_error:
                raise
            return base_record.model_copy(
                update={
                    "persisted": False,
                    "persistence_error": f"{type(exc).__name__}: {exc}",
                }
            )
        return candidate_persisted

    def get_audit_record(self, audit_id: str) -> AuditLogRecord | None:
        """Fetch an audit record from the configured store by audit_id."""
        if self.store is None:
            return None
        return self.store.get_by_id(audit_id)

    def list_recent_records(self, limit: int = 50) -> list[AuditLogRecord]:
        """List recent audit records from the configured store."""
        if self.store is None:
            return []
        return self.store.list_recent(limit=limit)
