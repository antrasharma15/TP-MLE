"""Dashboard renders against a real (mock-model) DB without exceptions."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.test_lifecycle_engine import _build_engine


def test_dashboard_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine, *_ = _build_engine(tmp_path)
    res = engine.ingest("Our app uses React.", source="user")
    engine.refute_memory(res.outcomes[0].new_memory.memory_id)
    engine.ingest("Our app uses Angular.", source="user")
    engine.retrieve_context("Write a component.", task_domain="engineering")

    monkeypatch.setenv("SQLITE_DB_PATH", str(tmp_path / "engine_test.db"))
    at = AppTest.from_file(str(Path(__file__).parents[1] / "dashboard" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 5
