"""API smoke test using mock models (no downloads)."""

from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app, get_engine
from tests.test_lifecycle_engine import _build_engine


def test_api_ingest_context_refute_learning(tmp_path: Path) -> None:
    engine, *_ = _build_engine(tmp_path)
    app.dependency_overrides[get_engine] = lambda: engine
    try:
        c = TestClient(app)
        assert c.get("/health").json() == {"status": "ok"}
        r = c.post("/memories/ingest", json={"text": "Our app uses Angular.", "timestamp": "2026-03-01T12:00:00Z"})
        assert r.status_code == 200
        mem_id = r.json()["outcomes"][0]["new_memory"]["memory_id"]

        ctx = c.post("/context", json={"query": "Write an Angular component.", "task_domain": "engineering",
                                       "current_time": "2026-03-01T12:00:00Z"}).json()
        assert "Angular" in ctx["built_context"]["context_text"]

        assert [m["memory_id"] for m in c.get("/memories", params={"status": "active"}).json()] == [mem_id]
        before = c.get("/learning").json()["source_trust"]["user"]
        assert c.post(f"/memories/{mem_id}/refute", json={}).status_code == 200
        assert c.get("/learning").json()["source_trust"]["user"] < before
        assert c.get("/memories", params={"status": "superseded"}).json()[0]["memory_id"] == mem_id

        assert c.get("/memories/nope").status_code == 404
        assert c.post("/memories/nope/confirm", json={}).status_code == 400
        assert c.get("/conflicts").status_code == 200
        assert c.get("/audit/lifecycle").status_code == 200
        assert c.get("/audit/retrieval").status_code == 200
    finally:
        app.dependency_overrides.clear()
