"""SQLite storage backend for TP-MLE memory records."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Iterator

from tp_mle.models.schemas import Memory, MemoryStatus

_MEMORY_COLUMNS = (
    "memory_id, fact, slot_key, domain, source, "
    "source_trust, confidence, timestamp, status"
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
        """Create the memories table and indexes if they do not already exist."""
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
                    status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'suppressed'))
                )
                """
            )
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
        return Memory(
            memory_id=row["memory_id"],
            fact=row["fact"],
            slot_key=row["slot_key"],
            domain=row["domain"],
            source=row["source"],
            source_trust=row["source_trust"],
            confidence=row["confidence"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            status=MemoryStatus(row["status"]),
        )

    def insert_memory(self, memory: Memory) -> Memory:
        """Insert a new Memory record into SQLite and return it."""
        with self._connection() as conn:
            conn.execute(
                f"""
                INSERT INTO memories ({_MEMORY_COLUMNS})
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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

    def close(self) -> None:
        """Close the persistent connection if running in ':memory:' mode."""
        if self._in_memory_conn is not None:
            self._in_memory_conn.close()
            self._in_memory_conn = None
