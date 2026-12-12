"""Tests for Phase 3 configuration, factory wiring, and opt-in live model checks.

Offline configuration and mocked factory tests always run without downloading
models. Real-model integration tests are skipped unless `TP_MLE_RUN_LIVE_TESTS=1`.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tp_mle import build_lifecycle_engine
from tp_mle.config import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_HF_CACHE_DIR,
    DEFAULT_NLI_MODEL,
    TPMLESettings,
    configure_hf_cache,
    resolve_hf_cache_dir,
)
from tp_mle.contradiction.nli_backend import HuggingFaceNLIBackend
from tp_mle.contradiction.schemas import NLIRelation
from tp_mle.lifecycle.schemas import MemoryUpdateAction
from tp_mle.models.schemas import Memory, MemoryStatus
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import (
    ChromaVectorStore,
    SentenceTransformerEmbeddingBackend,
    StructuredEmbeddingFormatter,
)


def test_settings_and_hf_cache_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache_target = tmp_path / "hf_cache"
    monkeypatch.setenv("HF_CACHE_DIR", str(cache_target))
    monkeypatch.setenv("MODEL_LOCAL_FILES_ONLY", "true")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)

    resolved = configure_hf_cache()
    assert resolved == cache_target.resolve()
    assert os.environ["HF_HOME"] == str(resolved)
    assert os.environ["HF_HUB_CACHE"] == str(resolved / "hub")
    assert os.environ["SENTENCE_TRANSFORMERS_HOME"] == str(resolved)

    settings = TPMLESettings.from_env()
    assert settings.embedding_model == DEFAULT_EMBEDDING_MODEL
    assert settings.nli_model == DEFAULT_NLI_MODEL
    assert settings.hf_cache_dir == cache_target.resolve()
    assert settings.local_files_only is True


def test_build_lifecycle_engine_is_lazy_and_respects_cache_settings(tmp_path: Path) -> None:
    settings = TPMLESettings(
        sqlite_db_path=tmp_path / "mem.db",
        chroma_persist_dir=tmp_path / "chroma",
        chroma_collection_name="tp_mle_memories_minilm_384",
        hf_cache_dir=tmp_path / "hf_cache",
        model_device="cpu",
        local_files_only=True,
    )
    engine = build_lifecycle_engine(settings, warm_up=False)
    nli = engine.contradiction_detector.nli_backend
    assert isinstance(nli, HuggingFaceNLIBackend)
    assert nli.is_loaded is False
    assert nli.cache_dir == tmp_path / "hf_cache"
    assert nli.local_files_only is True

    vec = engine.vector_store
    assert isinstance(vec, ChromaVectorStore)
    assert vec.collection_name == "tp_mle_memories_minilm_384"
    assert isinstance(vec.embedding_backend, SentenceTransformerEmbeddingBackend)
    assert vec.embedding_backend.is_loaded is False
    assert vec.embedding_backend.cache_folder == tmp_path / "hf_cache"
    assert vec.embedding_backend.local_files_only is True


def test_sentencepiece_helpful_error_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakeTransformers:
        class AutoTokenizer:
            @staticmethod
            def from_pretrained(*args: object, **kwargs: object) -> object:
                raise ImportError(
                    "DebertaV2Tokenizer requires the SentencePiece library."
                )

        class AutoModelForSequenceClassification:
            @staticmethod
            def from_pretrained(*args: object, **kwargs: object) -> object:
                return SimpleNamespace(config=SimpleNamespace(id2label={0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"}))

    import sys

    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)
    monkeypatch.setitem(sys.modules, "transformers", _FakeTransformers)
    backend = HuggingFaceNLIBackend(cache_dir=tmp_path / "hf_cache")
    with pytest.raises(RuntimeError, match="sentencepiece"):
        backend.warm_up()


LIVE_ENABLED = os.environ.get("TP_MLE_RUN_LIVE_TESTS") == "1"


@pytest.mark.skipif(
    not LIVE_ENABLED,
    reason="Set TP_MLE_RUN_LIVE_TESTS=1 to run tests requiring live HF models.",
)
def test_live_nli_embedding_and_lifecycle_smoke(tmp_path: Path) -> None:
    cache_dir = configure_hf_cache(resolve_hf_cache_dir(DEFAULT_HF_CACHE_DIR))

    nli = HuggingFaceNLIBackend(device="cpu", cache_dir=cache_dir)
    nli.warm_up()
    assert nli.is_loaded is True

    ent = nli.predict("Our app uses React.", "Our web client uses React.")
    contra = nli.predict("Our app uses React.", "Our app uses Angular.")
    neut = nli.predict("Our app uses React.", "I like strong coffee in the morning.")

    assert ent.relation == NLIRelation.ENTAILMENT
    assert contra.relation == NLIRelation.CONTRADICTION
    assert neut.relation == NLIRelation.NEUTRAL

    emb = SentenceTransformerEmbeddingBackend(device="cpu", cache_folder=cache_dir)
    emb.warm_up()
    assert emb.is_loaded is True

    vecs = emb.embed_texts(
        [
            "Our app uses Angular for the frontend.",
            "I enjoy studying cell biology and microbiology.",
        ]
    )
    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    q_vec = emb.embed_query("Help me write an Angular frontend component.")
    assert float(np.dot(vecs[0], q_vec)) > float(np.dot(vecs[1], q_vec))

    store = SQLiteMemoryStore(tmp_path / "live.db")
    chroma = ChromaVectorStore(
        embedding_backend=emb,
        collection_name="tp_mle_memories_minilm_384_test",
        persist_directory=tmp_path / "chroma",
    )
    engine = build_lifecycle_engine(
        store=store,
        vector_store=chroma,
        nli_backend=nli,
    )

    r1 = engine.ingest("Our app uses React.", source="user")
    assert r1.outcomes[0].action == MemoryUpdateAction.INSERTED_ACTIVE

    r2 = engine.ingest("Our app uses Angular.", source="user")
    assert r2.outcomes[0].action in {
        MemoryUpdateAction.CONFLICT_CONFIDENCE_UPDATED,
        MemoryUpdateAction.EXISTING_SUPERSEDED,
    }

    conflicts = store.list_unresolved_conflicts()
    assert len(conflicts) == 1
    win_id = r2.outcomes[0].new_memory.memory_id
    engine.resolve_conflict(conflicts[0].conflict_id, win_id, source="user")

    ctx = engine.retrieve_context(
        "Help me write an Angular component.", task_domain="engineering"
    )
    assert any("Angular" in item.fact for item in ctx.built_context.included_confirmed)
    assert all("React" not in item.fact for item in ctx.built_context.included_confirmed)
    assert torch.device("cpu") is not None


@pytest.mark.skipif(
    not LIVE_ENABLED,
    reason="Set TP_MLE_RUN_LIVE_TESTS=1 to run tests requiring live HF models.",
)
def test_live_phase3_3_semantics_and_structured_retrieval(tmp_path: Path) -> None:
    cache_dir = configure_hf_cache(resolve_hf_cache_dir(DEFAULT_HF_CACHE_DIR))
    nli = HuggingFaceNLIBackend(device="cpu", cache_dir=cache_dir)
    emb = SentenceTransformerEmbeddingBackend(device="cpu", cache_folder=cache_dir)

    store = SQLiteMemoryStore(tmp_path / "live_p33.db")
    chroma = ChromaVectorStore(
        embedding_backend=emb,
        collection_name="tp_mle_memories_minilm_384_v2_test",
        persist_directory=tmp_path / "chroma_v2",
        embedding_formatter=StructuredEmbeddingFormatter(),
    )
    engine = build_lifecycle_engine(store=store, vector_store=chroma, nli_backend=nli)

    # 1. Indirect query via structured embeddings
    engine.ingest("Our app uses Next.js.", source="user")
    indirect_ctx = engine.retrieve_context(
        "Build a responsive navbar layout.", task_domain="engineering"
    )
    assert any("Next.js" in e.fact for e in indirect_ctx.built_context.included_confirmed)

    # 2. Negated Java invalidates Java without harming Kotlin
    engine.ingest("I prefer Java.", source="user")
    engine.ingest("I prefer Kotlin.", source="user")
    engine.ingest("I do not prefer Java.", source="user")
    lang_ctx = engine.retrieve_context(
        "Recommend a language for an Android service.", task_domain="engineering"
    )
    assert any("Kotlin" in e.fact for e in lang_ctx.built_context.included_confirmed)
    assert all("Java" not in e.fact for e in lang_ctx.built_context.included_confirmed)

    # 3. Polysemy: programming Rust allowed, ordinary rust blocked
    engine.ingest("I prefer Rust.", source="user")
    engine.ingest("Rainwater caused rust on our old garden gate.", source="user")
    rust_ctx = engine.retrieve_context(
        "Write a Rust memory-safe parser.", task_domain="engineering"
    )
    confirmed = [e.fact for e in rust_ctx.built_context.included_confirmed]
    assert "I prefer Rust." in confirmed
    assert "Rainwater caused rust on our old garden gate." not in confirmed
