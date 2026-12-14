"""SQLite storage backend for TP-MLE memory records."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3

from tp_mle.models.schemas import Memory, MemoryConflict, MemoryPolarity, MemoryStatus

_MEMORY_COLUMNS = (
    "memory_id, fact, slot_key, domain, source, "
    "source_trust, confidence, timestamp, last_verified_at, "
    "verification_required, status, "
    "polarity, canonical_slot_key, canonical_domain, entity_mentions, sense_tags"
)

_CONFLICT_COLUMNS = (
    "conflict_id, existing_memory_id, new_memory_id, slot_key, "
    "contradiction_score, status, winning_memory_id, resolution_reason, "
    "created_at, resolved_at"
)


class SQLiteMemoryStore:
    """Manages structured persistence of Memory records using Python's sqlite3."""

    def __init__(self, db_path: str | Path = "data/sqlite/tp_mle.db") -> None:
        """Initialize the SQLite store and create the database/tables if missing."""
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
        """Create the memories table/indexes and migrate missing columns if needed."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    fact TEXT NOT NULL,
                    slot_key TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    source TEXT NOT NULL,
                    source_trust REAL NOT NULL CHECK (source_trust >= 0.0 AND source_trust <= 1.0),
                    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
                    timestamp TEXT NOT NULL,
                    last_verified_at TEXT,
                    verification_required INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'suppressed'))
                )
                """
            )
            existing_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            if "last_verified_at" not in existing_columns:
                conn.execute("ALTER TABLE memories ADD COLUMN last_verified_at TEXT")
            if "verification_required" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN verification_required INTEGER NOT NULL DEFAULT 0"
                )
            if "polarity" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN polarity TEXT NOT NULL DEFAULT 'positive'"
                )
            if "canonical_slot_key" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN canonical_slot_key TEXT"
                )
            if "canonical_domain" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN canonical_domain TEXT"
                )
            if "entity_mentions" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN entity_mentions TEXT NOT NULL DEFAULT '[]'"
                )
            if "sense_tags" not in existing_columns:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN sense_tags TEXT NOT NULL DEFAULT '[]'"
                )

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_status ON memories (status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_slot_key ON memories (slot_key)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_canonical_slot ON memories (canonical_slot_key)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_domain ON memories (domain)"
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_conflicts (
                    conflict_id TEXT PRIMARY KEY,
                    existing_memory_id TEXT NOT NULL,
                    new_memory_id TEXT NOT NULL,
                    slot_key TEXT NOT NULL,
                    contradiction_score REAL NOT NULL CHECK (contradiction_score >= 0.0 AND contradiction_score <= 1.0),
                    status TEXT NOT NULL CHECK (status IN ('unresolved', 'resolved')),
                    winning_memory_id TEXT,
                    resolution_reason TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conflicts_existing_status ON memory_conflicts (existing_memory_id, status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conflicts_new_status ON memory_conflicts (new_memory_id, status)"
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS applied_contradictions (
                    evidence_id TEXT PRIMARY KEY,
                    target_memory_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    fact_hash TEXT NOT NULL,
                    hash_algorithm TEXT NOT NULL,
                    applied_at TEXT NOT NULL,
                    UNIQUE (target_memory_id, source, fact_hash)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_applied_contradictions_target ON applied_contradictions (target_memory_id)"
            )

    @staticmethod
    def _format_timestamp(ts: datetime) -> str:
        """Normalize a datetime to an ISO-8601 UTC string."""
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)
        return ts.isoformat()

    @staticmethod
    def _parse_json_list(raw: str | None) -> list[str]:
        if not raw:
            return []
        try:
            loaded = json.loads(raw)
        except (TypeError, ValueError):
            return []
        return [str(x) for x in loaded] if isinstance(loaded, list) else []

    @classmethod
    def _row_to_memory(cls, row: sqlite3.Row) -> Memory:
        """Convert a SQLite Row into a validated Memory instance."""
        raw_verified_at = row["last_verified_at"]
        raw_polarity = row["polarity"] or MemoryPolarity.POSITIVE.value
        return Memory(
            memory_id=row["memory_id"],
            fact=row["fact"],
            slot_key=row["slot_key"],
            domain=row["domain"],
            source=row["source"],
            source_trust=row["source_trust"],
            confidence=row["confidence"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            last_verified_at=(
                datetime.fromisoformat(raw_verified_at)
                if raw_verified_at is not None
                else None
            ),
            verification_required=bool(row["verification_required"]),
            status=MemoryStatus(row["status"]),
            polarity=MemoryPolarity(raw_polarity),
            canonical_slot_key=row["canonical_slot_key"],
            canonical_domain=row["canonical_domain"],
            entity_mentions=cls._parse_json_list(row["entity_mentions"]),
            sense_tags=cls._parse_json_list(row["sense_tags"]),
        )

    @staticmethod
    def _row_to_conflict(row: sqlite3.Row) -> MemoryConflict:
        """Convert a SQLite Row into a validated MemoryConflict instance."""
        raw_resolved = row["resolved_at"]
        return MemoryConflict(
            conflict_id=row["conflict_id"],
            existing_memory_id=row["existing_memory_id"],
            new_memory_id=row["new_memory_id"],
            slot_key=row["slot_key"],
            contradiction_score=row["contradiction_score"],
            status=row["status"],
            winning_memory_id=row["winning_memory_id"],
            resolution_reason=row["resolution_reason"],
            created_at=datetime.fromisoformat(row["created_at"]),
            resolved_at=(
                datetime.fromisoformat(raw_resolved)
                if raw_resolved is not None
                else None
            ),
        )

    @classmethod
    def _insert_memory_in_conn(cls, conn: sqlite3.Connection, memory: Memory) -> None:
        verified_at_str = (
            cls._format_timestamp(memory.last_verified_at)
            if memory.last_verified_at is not None
            else None
        )
        conn.execute(
            f"""
            INSERT INTO memories ({_MEMORY_COLUMNS})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory.memory_id,
                memory.fact,
                memory.slot_key,
                memory.domain,
                memory.source,
                memory.source_trust,
                memory.confidence,
                cls._format_timestamp(memory.timestamp),
                verified_at_str,
                int(memory.verification_required),
                memory.status.value,
                memory.polarity.value,
                memory.canonical_slot_key,
                memory.canonical_domain,
                json.dumps(memory.entity_mentions),
                json.dumps(memory.sense_tags),
            ),
        )

    def insert_memory(self, memory: Memory) -> Memory:
        """Insert a new Memory record into SQLite and return it."""
        with self._connection() as conn:
            self._insert_memory_in_conn(conn, memory)
        return memory

    def get_memory_by_id(self, memory_id: str) -> Memory | None:
        """Retrieve a single Memory by its ID, or None if not found."""
        with self._connection() as conn:
            row = conn.execute(
                f"SELECT {_MEMORY_COLUMNS} FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_memory(row)

    def list_active_memories(self) -> list[Memory]:
        """Return all memories whose status is 'active', newest first."""
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_MEMORY_COLUMNS}
                FROM memories
                WHERE status = ?
                ORDER BY timestamp DESC
                """,
                (MemoryStatus.ACTIVE.value,),
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def list_memories(self, status: MemoryStatus | None = None) -> list[Memory]:
        """Return memories (optionally of one status), newest first. Used by API/dashboard."""
        where, params = ("WHERE status = ?", (status.value,)) if status else ("", ())
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT {_MEMORY_COLUMNS} FROM memories {where} ORDER BY timestamp DESC",
                params,
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def list_active_memories_by_slot_key(self, slot_key: str) -> list[Memory]:
        """Return active memories matching a given slot_key, newest first."""
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_MEMORY_COLUMNS}
                FROM memories
                WHERE status = ? AND slot_key = ?
                ORDER BY timestamp DESC
                """,
                (MemoryStatus.ACTIVE.value, slot_key),
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def list_active_contradiction_candidates(
        self, canonical_slot_key: str
    ) -> list[Memory]:
        """Return active memories matching canonical_slot_key across slot_key and canonical_slot_key."""
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_MEMORY_COLUMNS}
                FROM memories
                WHERE status = ? AND (slot_key = ? OR canonical_slot_key = ?)
                ORDER BY timestamp DESC
                """,
                (MemoryStatus.ACTIVE.value, canonical_slot_key, canonical_slot_key),
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def list_active_memories_filtered(
        self,
        *,
        domain: str | None = None,
        slot_key: str | None = None,
    ) -> list[Memory]:
        """Return active memories matching optional domain and slot_key filters."""
        clauses = ["status = ?"]
        params: list[str] = [MemoryStatus.ACTIVE.value]

        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        if slot_key is not None:
            clauses.append("slot_key = ?")
            params.append(slot_key)

        where_sql = " AND ".join(clauses)
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_MEMORY_COLUMNS}
                FROM memories
                WHERE {where_sql}
                ORDER BY timestamp DESC
                """,
                params,
            ).fetchall()
        return [self._row_to_memory(row) for row in rows]

    def get_memories_by_ids(self, memory_ids: Sequence[str]) -> list[Memory]:
        """Batch-fetch Memory records by IDs in a single query per chunk (avoids N+1)."""
        unique_ids = list(dict.fromkeys(memory_ids))
        if not unique_ids:
            return []

        records_by_id: dict[str, Memory] = {}
        chunk_size = 900
        with self._connection() as conn:
            for start in range(0, len(unique_ids), chunk_size):
                chunk = unique_ids[start : start + chunk_size]
                placeholders = ", ".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT {_MEMORY_COLUMNS} FROM memories WHERE memory_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                for row in rows:
                    memory = self._row_to_memory(row)
                    records_by_id[memory.memory_id] = memory

        return [
            records_by_id[mem_id] for mem_id in unique_ids if mem_id in records_by_id
        ]

    def update_memory_status(
        self, memory_id: str, new_status: MemoryStatus | str
    ) -> bool:
        """Update a memory's status; return True if a record was updated."""
        validated_status = MemoryStatus(new_status)
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE memories SET status = ? WHERE memory_id = ?",
                (validated_status.value, memory_id),
            )
        return cursor.rowcount > 0

    def update_last_verified_at(
        self, memory_id: str, verified_at: datetime | None = None
    ) -> bool:
        """Refresh last_verified_at without modifying creation timestamp; return True if updated."""
        ts = verified_at if verified_at is not None else datetime.now(timezone.utc)
        formatted = self._format_timestamp(ts)
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE memories SET last_verified_at = ? WHERE memory_id = ?",
                (formatted, memory_id),
            )
        return cursor.rowcount > 0

    def update_memory_confidence(self, memory_id: str, new_confidence: float) -> bool:
        """Persist an updated confidence score in [0.0, 1.0]; return True if updated."""
        if not math.isfinite(new_confidence) or not 0.0 <= new_confidence <= 1.0:
            raise ValueError(
                f"new_confidence must be a finite float in [0.0, 1.0], got {new_confidence!r}."
            )
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE memories SET confidence = ? WHERE memory_id = ?",
                (float(new_confidence), memory_id),
            )
        return cursor.rowcount > 0

    def update_verification_required(self, memory_id: str, required: bool) -> bool:
        """Update verification_required flag for a memory; return True if updated."""
        with self._connection() as conn:
            cursor = conn.execute(
                "UPDATE memories SET verification_required = ? WHERE memory_id = ?",
                (int(bool(required)), memory_id),
            )
        return cursor.rowcount > 0

    def get_conflict_by_id(self, conflict_id: str) -> MemoryConflict | None:
        """Retrieve a MemoryConflict record by its conflict_id."""
        with self._connection() as conn:
            row = conn.execute(
                f"SELECT {_CONFLICT_COLUMNS} FROM memory_conflicts WHERE conflict_id = ?",
                (conflict_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_conflict(row)

    def list_unresolved_conflicts(
        self, memory_id: str | None = None
    ) -> list[MemoryConflict]:
        """List unresolved conflicts, optionally scoped to one memory_id."""
        with self._connection() as conn:
            if memory_id is None:
                rows = conn.execute(
                    f"""
                    SELECT {_CONFLICT_COLUMNS}
                    FROM memory_conflicts
                    WHERE status = 'unresolved'
                    ORDER BY created_at DESC
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT {_CONFLICT_COLUMNS}
                    FROM memory_conflicts
                    WHERE status = 'unresolved'
                      AND (existing_memory_id = ? OR new_memory_id = ?)
                    ORDER BY created_at DESC
                    """,
                    (memory_id, memory_id),
                ).fetchall()
        return [self._row_to_conflict(row) for row in rows]

    @staticmethod
    def _has_unresolved_conflicts_in_conn(
        conn: sqlite3.Connection, memory_id: str
    ) -> bool:
        row = conn.execute(
            """
            SELECT 1 FROM memory_conflicts
            WHERE status = 'unresolved'
              AND (existing_memory_id = ? OR new_memory_id = ?)
            LIMIT 1
            """,
            (memory_id, memory_id),
        ).fetchone()
        return row is not None

    def has_unresolved_conflicts(self, memory_id: str) -> bool:
        """Return True if memory_id participates in any unresolved conflict."""
        with self._connection() as conn:
            return self._has_unresolved_conflicts_in_conn(conn, memory_id)

    def has_applied_contradiction(
        self, target_memory_id: str, source: str, fact_hash: str
    ) -> bool:
        """Return True if this exact contradiction evidence fingerprint was already applied."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM applied_contradictions
                WHERE target_memory_id = ? AND source = ? AND fact_hash = ?
                LIMIT 1
                """,
                (target_memory_id, source, fact_hash),
            ).fetchone()
        return row is not None

    def apply_lifecycle_batch(
        self,
        *,
        inserts: Sequence[Memory] = (),
        confidence_updates: Mapping[str, float] | None = None,
        status_updates: Mapping[str, MemoryStatus | str] | None = None,
        verification_required_updates: Mapping[str, bool] | None = None,
        last_verified_updates: Mapping[str, datetime] | None = None,
        new_conflicts: Sequence[MemoryConflict] = (),
        resolved_conflicts: Sequence[tuple[str, str | None, str, datetime]] = (),
        applied_contradictions: Sequence[tuple[str, str, str, str, str, datetime]] = (),
        recalculate_verification_for: Sequence[str] = (),
    ) -> None:
        """Atomically apply lifecycle updates in a single SQLite transaction."""
        for mem_id, conf in (confidence_updates or {}).items():
            if not math.isfinite(conf) or not 0.0 <= conf <= 1.0:
                raise ValueError(
                    f"confidence_updates[{mem_id!r}] must be in [0.0, 1.0], got {conf!r}."
                )
        validated_statuses = {
            mem_id: MemoryStatus(st).value
            for mem_id, st in (status_updates or {}).items()
        }

        with self._connection() as conn:
            for mem in inserts:
                self._insert_memory_in_conn(conn, mem)

            for mem_id, conf in (confidence_updates or {}).items():
                conn.execute(
                    "UPDATE memories SET confidence = ? WHERE memory_id = ?",
                    (float(conf), mem_id),
                )

            for mem_id, status_val in validated_statuses.items():
                conn.execute(
                    "UPDATE memories SET status = ? WHERE memory_id = ?",
                    (status_val, mem_id),
                )

            for mem_id, required in (verification_required_updates or {}).items():
                conn.execute(
                    "UPDATE memories SET verification_required = ? WHERE memory_id = ?",
                    (int(bool(required)), mem_id),
                )

            for mem_id, verified_ts in (last_verified_updates or {}).items():
                conn.execute(
                    "UPDATE memories SET last_verified_at = ? WHERE memory_id = ?",
                    (self._format_timestamp(verified_ts), mem_id),
                )

            for conflict in new_conflicts:
                conn.execute(
                    f"""
                    INSERT INTO memory_conflicts ({_CONFLICT_COLUMNS})
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        conflict.conflict_id,
                        conflict.existing_memory_id,
                        conflict.new_memory_id,
                        conflict.slot_key,
                        conflict.contradiction_score,
                        conflict.status,
                        conflict.winning_memory_id,
                        conflict.resolution_reason,
                        self._format_timestamp(conflict.created_at),
                        (
                            self._format_timestamp(conflict.resolved_at)
                            if conflict.resolved_at is not None
                            else None
                        ),
                    ),
                )

            for conflict_id, winning_id, reason, resolved_ts in resolved_conflicts:
                conn.execute(
                    """
                    UPDATE memory_conflicts
                    SET status = 'resolved',
                        winning_memory_id = ?,
                        resolution_reason = ?,
                        resolved_at = ?
                    WHERE conflict_id = ?
                    """,
                    (
                        winning_id,
                        reason,
                        self._format_timestamp(resolved_ts),
                        conflict_id,
                    ),
                )

            for (
                evidence_id,
                target_id,
                source,
                fact_hash,
                hash_algo,
                applied_ts,
            ) in applied_contradictions:
                conn.execute(
                    """
                    INSERT INTO applied_contradictions (
                        evidence_id, target_memory_id, source, fact_hash, hash_algorithm, applied_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        evidence_id,
                        target_id,
                        source,
                        fact_hash,
                        hash_algo,
                        self._format_timestamp(applied_ts),
                    ),
                )

            for mem_id in dict.fromkeys(recalculate_verification_for):
                has_conflict = self._has_unresolved_conflicts_in_conn(conn, mem_id)
                conn.execute(
                    "UPDATE memories SET verification_required = ? WHERE memory_id = ?",
                    (int(has_conflict), mem_id),
                )

    def close(self) -> None:
        """Close the persistent connection if running in ':memory:' mode."""
        if self._in_memory_conn is not None:
            self._in_memory_conn.close()
            self._in_memory_conn = None
