"""API key auth, per-user memory isolation and the /answer endpoint (mock models, fake LLM)."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

import api.main as main
from evaluation.backends import EvaluationMockEmbeddingBackend, EvaluationMockNLIBackend
from tp_mle.config import TPMLESettings


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    cfg = TPMLESettings(
        sqlite_db_path=tmp_path / "tp.db", chroma_persist_dir=tmp_path / "chroma",
        hf_cache_dir=tmp_path / "hf", fact_extractor="rule", api_key="s3cret",
    )
    monkeypatch.setattr(main, "get_settings", lambda: cfg)
    monkeypatch.setattr(main, "_shared_backends", lambda: (EvaluationMockEmbeddingBackend(), EvaluationMockNLIBackend()))
    main._engine_for.cache_clear()
    yield TestClient(main.app)
    main._engine_for.cache_clear()


def test_api_key_required_except_health(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    assert client.get("/memories").status_code == 401
    assert client.get("/memories", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/memories", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_users_have_separate_memories(client: TestClient) -> None:
    alice = {"X-API-Key": "s3cret", "X-User-Id": "alice"}
    bob = {"X-API-Key": "s3cret", "X-User-Id": "bob"}
    assert client.post("/memories/ingest", json={"text": "Our app uses React."}, headers=alice).status_code == 200
    assert [m["fact"] for m in client.get("/memories", headers=alice).json()] == ["Our app uses React."]
    assert client.get("/memories", headers=bob).json() == []
    bad = {"X-API-Key": "s3cret", "X-User-Id": "../etc"}
    assert client.get("/memories", headers=bad).status_code == 400


def test_answer_uses_llm_with_memory_context(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    def fake_chat(self, system: str, user: str, *, json_mode: bool = False) -> str:
        seen["system"], seen["user"] = system, user
        return "Use Angular."

    monkeypatch.setattr(main.OllamaClient, "chat", fake_chat)
    h = {"X-API-Key": "s3cret"}
    client.post("/memories/ingest", json={"text": "We moved to Angular."}, headers=h)
    r = client.post("/answer", json={"query": "Write a frontend component.", "task_domain": "engineering"}, headers=h)
    assert r.status_code == 200
    assert r.json()["answer"] == "Use Angular."
    assert "We moved to Angular." in seen["system"] and seen["user"] == "Write a frontend component."


def test_answer_reports_missing_llm(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(self, *a, **k):
        raise OSError("connection refused")

    monkeypatch.setattr(main.OllamaClient, "chat", down)
    r = client.post("/answer", json={"query": "hi"}, headers={"X-API-Key": "s3cret"})
    assert r.status_code == 503 and "ollama pull" in r.json()["detail"]
