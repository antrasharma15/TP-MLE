"""SQLite storage backend for TP-MLE memory records."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

from tp_mle.models.schemas import Memory, MemoryStatus

_MEMORY_COLUMNS = (
    "memory_id, fact, slot_key, domain, source, "
    "source_trust, confidence, timestamp, last_verified_at, status"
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

            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_status ON memories (status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_slot_key ON memories (slot_key)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_memories_domain ON memories (domain)"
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
    def _row_to_memory(row: sqlite3.Row) -> Memory:
        """Convert a SQLite Row into a validated Memory instance."""
        raw_verified_at = row["last_verified_at"]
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
            status=MemoryStatus(row["status"]),
        )

    def insert_memory(self, memory: Memory) -> Memory:
        """Insert a new Memory record into SQLite and return it."""
        verified_at_str = (
            self._format_timestamp(memory.last_verified_at)
            if memory.last_verified_at is not None
            else None
        )
        with self._connection() as conn:
            conn.execute(
                f"""
                INSERT INTO memories ({_MEMORY_COLUMNS})
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory.memory_id,
                    memory.fact,
                    memory.slot_key,
                    memory.domain,
                    memory.source,
                    memory.source_trust,
                    memory.confidence,
                    self._format_timestamp(memory.timestamp),
                    verified_at_str,
                    memory.status.value,
                ),
            )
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

    def close(self) -> None:
        """Close the persistent connection if running in ':memory:' mode."""
        if self._in_memory_conn is not None:
            self._in_memory_conn.close()
            self._in_memory_conn = None
