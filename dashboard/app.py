"""Streamlit dashboard for inspecting memories, provenance, belief decay, contradictions, and audit logs.

Read-only: opens the SQLite DB directly, loads no ML models.
Run (Windows PowerShell, from the repo root):
    $env:PYTHONPATH = "src;."
    streamlit run dashboard/app.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from tp_mle.config import TPMLESettings, resolve_project_root
from tp_mle.context.audit_logger import SQLiteAuditStore
from tp_mle.decay.temporal_decay import TemporalDecayCalculator
from tp_mle.learning import OnlineCalibrator
from tp_mle.lifecycle import SQLiteLifecycleAuditStore
from tp_mle.models.schemas import MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore

st.set_page_config(page_title="TP-MLE Dashboard", layout="wide")
st.title("TP-MLE Memory Dashboard")

default_db = TPMLESettings.from_env().sqlite_db_path
if not default_db.is_absolute():
    default_db = resolve_project_root() / default_db
db_path = Path(st.sidebar.text_input("SQLite DB", str(default_db)))
if not db_path.exists():
    st.warning(f"No database at {db_path}. Ingest some memories via the API first.")
    st.stop()

store = SQLiteMemoryStore(db_path)
calibrator = OnlineCalibrator.load(db_path.with_suffix(".calibration.json"))
decay = TemporalDecayCalculator(alpha=calibrator.alpha)
decay.domain_half_lives.update(calibrator.learned_half_lives(dict(decay.domain_half_lives)))
now = datetime.now(timezone.utc)

status_filter = st.sidebar.selectbox("Status", ["all", *(s.value for s in MemoryStatus)])
memories = store.list_memories(None if status_filter == "all" else MemoryStatus(status_filter))

tab_mem, tab_decay, tab_conf, tab_learn, tab_audit = st.tabs(
    ["Memories", "Belief decay", "Conflicts", "Learned parameters", "Audit trail"]
)

with tab_mem:
    rows = []
    for m in memories:
        d = decay.compute_effective_confidence(m, current_time=now)
        rows.append({
            "memory_id": m.memory_id, "fact": m.fact, "slot_key": m.slot_key,
            "domain": m.domain, "status": m.status.value, "source": str(m.source),
            "source_trust": round(m.source_trust, 3), "stored_belief": round(m.confidence, 3),
            "belief_now": round(d.effective_confidence, 3), "half_life_days": round(d.half_life_days, 1),
            "verification_required": m.verification_required,
            "timestamp": m.timestamp, "last_verified_at": m.last_verified_at,
        })
    st.caption(f"{len(rows)} memories")
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab_decay:
    if not memories:
        st.info("No memories.")
    else:
        labels = {f"{m.fact}  [{m.status.value}]": m for m in memories}
        mem = labels[st.selectbox("Memory", list(labels))]
        horizon = st.slider("Days ahead", 30, 730, 365)
        ref = decay.select_reference_timestamp(mem) or now
        points = [
            {"day": day, "belief": decay.compute_effective_confidence(
                mem, current_time=ref + timedelta(days=day)).effective_confidence}
            for day in range(0, horizon + 1, max(1, horizon // 100))
        ]
        st.line_chart(pd.DataFrame(points).set_index("day"))
        st.caption("belief(t) = trust(source) x (beta / (beta + t))^alpha, t = days since last check")

with tab_conf:
    conflicts = store.list_unresolved_conflicts()
    st.caption(f"{len(conflicts)} unresolved conflicts")
    st.dataframe(pd.DataFrame([c.model_dump() for c in conflicts]), use_container_width=True)

with tab_learn:
    trust = calibrator.trust_weights()
    st.subheader("Source trust (learned from confirmations / refutations)")
    st.bar_chart(pd.DataFrame({"trust": {s.value: t for s, t in trust.items()}}))
    st.json({"observations": calibrator.source_counts})
    st.subheader("Half-life per category (days)")
    st.dataframe(pd.DataFrame({"half_life_days": decay.domain_half_lives}), use_container_width=True)

with tab_audit:
    limit = st.number_input("Rows", 10, 1000, 100)
    st.subheader("Lifecycle events")
    life = SQLiteLifecycleAuditStore(db_path).list_recent(int(limit))
    st.dataframe(pd.DataFrame([
        {"time": r.timestamp, "event": r.event_type, "source": r.source,
         "affected": len(r.affected_memory_ids), "superseded": ", ".join(r.superseded_memory_ids),
         "notes": r.notes} for r in life
    ]), use_container_width=True)
    st.subheader("Retrieval / context builds")
    ret = SQLiteAuditStore(db_path).list_recent(int(limit))
    st.dataframe(pd.DataFrame([r.model_dump(mode="json") for r in ret]), use_container_width=True)
