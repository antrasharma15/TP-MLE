"""Telecom NOC case study from the paper (Section 4.2), end to end."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import uuid

from evaluation.backends import EvaluationMockEmbeddingBackend, EvaluationMockNLIBackend
from tp_mle.engine import LifecycleEngine
from tp_mle.models.schemas import MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import ChromaVectorStore

DAY1 = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)


def test_noc_backup_ip_superseded_by_maintenance_log(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "noc.db")
    engine = LifecycleEngine(
        store=store,
        nli_backend=EvaluationMockNLIBackend(),
        vector_store=ChromaVectorStore(
            embedding_backend=EvaluationMockEmbeddingBackend(), collection_name=f"noc_{uuid.uuid4().hex}"
        ),
    )
    # Day 1: emergency failover, backup IP becomes active (tool log).
    r1 = engine.ingest("After the emergency failover the active IP is 172.16.10.5.", source="tool", timestamp=DAY1)
    backup = r1.outcomes[0].new_memory
    assert backup.slot_key == "network.active_ip"

    # Day 14: unused decay has lowered the backup memory's belief.
    day14 = DAY1 + timedelta(days=14)
    belief14 = engine.decay_calculator.compute_effective_confidence(backup, current_time=day14)
    assert 0.20 <= belief14.effective_confidence <= 0.35

    # Day 14: maintenance log restores the primary link. One log alone only
    # lowers the backup's belief and flags a conflict (doubt-and-check).
    engine.ingest("Maintenance log: primary link restored, the active IP is 172.16.10.1.", source="tool", timestamp=day14)
    after_log = store.get_memory_by_id(backup.memory_id)
    assert after_log.status == MemoryStatus.ACTIVE and after_log.verification_required
    assert after_log.confidence < backup.confidence

    # Day 14: monitoring corroborates it -> backup IP is superseded and archived.
    engine.ingest("Monitoring check: the active IP 172.16.10.1 is reachable.", source="tool", timestamp=day14 + timedelta(minutes=5))
    assert store.get_memory_by_id(backup.memory_id).status == MemoryStatus.SUPERSEDED

    # Day 20: packet drops -> ping commands must use the primary IP only.
    wf = engine.retrieve_context(
        "Packet drops reported. Which IP should the ping commands use?",
        task_domain="network", current_time=DAY1 + timedelta(days=20),
    )
    assert "172.16.10.1" in wf.built_context.context_text
    assert "172.16.10.5" not in wf.built_context.context_text
