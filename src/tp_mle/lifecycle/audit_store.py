"""Privacy-conscious lifecycle audit storage for Module 8 (LifecycleEngine)."""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
from pathlib import Path
import sqlite3
import uuid

from tp_mle.lifecycle.schemas import (
    ConfidenceChangeRecord,
    ContradictionTrace,
    LifecycleAuditRecord,
)
from tp_mle.storage.sqlite_store import SQLiteMemoryStore


class BaseLifecycleAuditStore(ABC):
    """Abstract store for LifecycleAuditRecord entries."""

    @abstractmethod
    def save(self, record: LifecycleAuditRecord) -> None:
        """Persist a LifecycleAuditRecord."""

    @abstractmethod
    def get_by_id(self, audit_id: str) -> LifecycleAuditRecord | None:
        """Retrieve a LifecycleAuditRecord by audit_id."""

    @abstractmethod
    def list_recent(self, limit: int = 50) -> list[LifecycleAuditRecord]:
        """Return recent LifecycleAuditRecord entries, newest first."""


class SQLiteLifecycleAuditStore(BaseLifecycleAuditStore):
    """SQLite backend storing lifecycle events in a dedicated 'lifecycle_audit_logs' table."""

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
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lifecycle_audit_logs (
                    audit_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    input_hash TEXT,
                    input_hash_algorithm TEXT,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lifecycle_audit_ts ON lifecycle_audit_logs (timestamp)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_lifecycle_audit_event ON lifecycle_audit_logs (event_type)"
            )

    def save(self, record: LifecycleAuditRecord) -> None:
        ts = SQLiteMemoryStore._format_timestamp(record.timestamp)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO lifecycle_audit_logs (
                    audit_id, timestamp, event_type, input_hash, input_hash_algorithm, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.audit_id,
                    ts,
                    record.event_type,
                    record.input_hash,
                    record.input_hash_algorithm,
                    record.model_dump_json(),
                ),
            )

    def get_by_id(self, audit_id: str) -> LifecycleAuditRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload_json FROM lifecycle_audit_logs WHERE audit_id = ?",
                (audit_id,),
            ).fetchone()
        if row is None:
            return None
        return LifecycleAuditRecord.model_validate_json(row["payload_json"])

    def list_recent(self, limit: int = 50) -> list[LifecycleAuditRecord]:
        if limit <= 0:
            return []
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM lifecycle_audit_logs ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            LifecycleAuditRecord.model_validate_json(row["payload_json"])
            for row in rows
        ]

    def close(self) -> None:
        if self._in_memory_conn is not None:
            self._in_memory_conn.close()
            self._in_memory_conn = None


class LifecycleAuditLogger:
    """Builds and persists privacy-conscious LifecycleAuditRecord events.

    Privacy model:
        - Omits raw user input text and raw Memory.fact strings.
        - Uses HMAC-SHA256 when `hmac_secret` is provided, falling back to
          plain SHA-256 when unconfigured (which does not resist dictionary
          attacks on short predictable inputs).
    """

    def __init__(
        self,
        store: BaseLifecycleAuditStore | None = None,
        *,
        hmac_secret: str | bytes | None = None,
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
        self.raise_on_store_error = raise_on_store_error

    def hash_text(self, text: str) -> tuple[str, str]:
        """Compute (hex_digest, algorithm_name) using HMAC-SHA256 or SHA-256 fallback."""
        payload = text.encode("utf-8")
        if self._hmac_secret is not None:
            digest = hmac.new(self._hmac_secret, payload, hashlib.sha256).hexdigest()
            return digest, "hmac-sha256"
        return hashlib.sha256(payload).hexdigest(), "sha256"

    def log_event(
        self,
        *,
        event_type: str,
        raw_input_text: str | None = None,
        source: str | None = None,
        extracted_count: int = 0,
        affected_memory_ids: list[str] | None = None,
        inserted_memory_ids: list[str] | None = None,
        superseded_memory_ids: list[str] | None = None,
        suppressed_memory_ids: list[str] | None = None,
        conflict_ids: list[str] | None = None,
        contradiction_traces: list[ContradictionTrace] | None = None,
        confidence_changes: list[ConfidenceChangeRecord] | None = None,
        vector_synced: bool = True,
        vector_sync_error: str | None = None,
        notes: str = "",
        timestamp: datetime | None = None,
    ) -> LifecycleAuditRecord:
        """Create and persist a LifecycleAuditRecord safely."""
        input_hash: str | None = None
        input_algo: str | None = None
        if raw_input_text is not None:
            input_hash, input_algo = self.hash_text(raw_input_text)

        ts = timestamp if timestamp is not None else datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)

        base_record = LifecycleAuditRecord(
            audit_id=str(uuid.uuid4()),
            timestamp=ts,
            event_type=event_type,
            input_hash=input_hash,
            input_hash_algorithm=input_algo,
            source=source,
            extracted_count=extracted_count,
            affected_memory_ids=list(dict.fromkeys(affected_memory_ids or [])),
            inserted_memory_ids=list(dict.fromkeys(inserted_memory_ids or [])),
            superseded_memory_ids=list(dict.fromkeys(superseded_memory_ids or [])),
            suppressed_memory_ids=list(dict.fromkeys(suppressed_memory_ids or [])),
            conflict_ids=list(dict.fromkeys(conflict_ids or [])),
            contradiction_traces=list(contradiction_traces or []),
            confidence_changes=list(confidence_changes or []),
            vector_synced=vector_synced,
            vector_sync_error=vector_sync_error,
            notes=notes,
            persisted=False,
            persistence_error=None,
        )

        if self.store is None:
            return base_record.model_copy(
                update={
                    "persisted": False,
                    "persistence_error": "No lifecycle audit store configured.",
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
