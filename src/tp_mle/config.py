"""Central configuration settings for TP-MLE (paths, model names, cache, and thresholds)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, Field

DEFAULT_SQLITE_DB_PATH = Path("data/sqlite/tp_mle.db")
DEFAULT_CHROMA_PERSIST_DIR = Path("data/chroma")
# Multilingual by default (English, Hindi and 50+ languages).
DEFAULT_CHROMA_LIVE_COLLECTION = "tp_mle_memories_multilingual_minilm_384"
DEFAULT_AUDIT_LOG_PATH = Path("data/logs/audit.jsonl")
DEFAULT_HF_CACHE_DIR = Path("D:/TP-MLE/data/hf_cache")
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
# English-only alternatives (smaller and faster):
#   EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
#   NLI_MODEL=cross-encoder/nli-deberta-v3-small
DEFAULT_FACT_EXTRACTOR = "ollama"  # "ollama" (falls back to rules if Ollama is down) or "rule"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2"


def resolve_project_root() -> Path:
    """Return the repository root directory (parent of src/)."""
    return Path(__file__).resolve().parents[2]


def resolve_hf_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve and create the Hugging Face / SentenceTransformers cache directory."""
    if cache_dir is not None:
        raw = Path(cache_dir)
    else:
        env_dir = os.environ.get("HF_CACHE_DIR") or os.environ.get("HF_HOME")
        raw = Path(env_dir) if env_dir else (resolve_project_root() / "data" / "hf_cache")

    if not raw.is_absolute():
        raw = resolve_project_root() / raw
    resolved = raw.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def configure_hf_cache(cache_dir: str | Path | None = None) -> Path:
    """Point Hugging Face Hub, Transformers, and SentenceTransformers at cache_dir."""
    resolved = resolve_hf_cache_dir(cache_dir)
    hub_dir = resolved / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(resolved)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(resolved)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    return resolved


class TPMLESettings(BaseModel):
    """Runtime settings for storage, real NLI/embedding models, and cache location."""

    sqlite_db_path: Path = Field(default=DEFAULT_SQLITE_DB_PATH)
    chroma_persist_dir: Path = Field(default=DEFAULT_CHROMA_PERSIST_DIR)
    chroma_collection_name: str = Field(default=DEFAULT_CHROMA_LIVE_COLLECTION)
    audit_log_path: Path = Field(default=DEFAULT_AUDIT_LOG_PATH)
    hf_cache_dir: Path = Field(default=DEFAULT_HF_CACHE_DIR)
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL)
    nli_model: str = Field(default=DEFAULT_NLI_MODEL)
    model_device: str | None = Field(default="cpu")
    local_files_only: bool = Field(default=False)
    hmac_secret: str | None = Field(default=None)
    fact_extractor: str = Field(default=DEFAULT_FACT_EXTRACTOR)
    ollama_url: str = Field(default=DEFAULT_OLLAMA_URL)
    ollama_model: str = Field(default=DEFAULT_OLLAMA_MODEL)
    api_key: str | None = Field(default=None)

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "TPMLESettings":
        """Load settings from environment variables and an optional .env file."""
        file_values: dict[str, str | None] = {}
        if env_file is not None and Path(env_file).exists():
            file_values = dotenv_values(env_file)
        elif (resolve_project_root() / ".env").exists():
            file_values = dotenv_values(resolve_project_root() / ".env")

        def _get(name: str, default: str | None = None) -> str | None:
            if name in os.environ and os.environ[name] != "":
                return os.environ[name]
            val = file_values.get(name)
            return val if val not in (None, "") else default

        local_only_raw = (_get("MODEL_LOCAL_FILES_ONLY", "false") or "false").strip().lower()
        cache_dir = resolve_hf_cache_dir(_get("HF_CACHE_DIR"))

        return cls(
            sqlite_db_path=Path(_get("SQLITE_DB_PATH", str(DEFAULT_SQLITE_DB_PATH)) or DEFAULT_SQLITE_DB_PATH),
            chroma_persist_dir=Path(_get("CHROMA_PERSIST_DIR", str(DEFAULT_CHROMA_PERSIST_DIR)) or DEFAULT_CHROMA_PERSIST_DIR),
            chroma_collection_name=_get("CHROMA_COLLECTION_NAME", DEFAULT_CHROMA_LIVE_COLLECTION) or DEFAULT_CHROMA_LIVE_COLLECTION,
            audit_log_path=Path(_get("AUDIT_LOG_PATH", str(DEFAULT_AUDIT_LOG_PATH)) or DEFAULT_AUDIT_LOG_PATH),
            hf_cache_dir=cache_dir,
            embedding_model=_get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL) or DEFAULT_EMBEDDING_MODEL,
            nli_model=_get("NLI_MODEL", DEFAULT_NLI_MODEL) or DEFAULT_NLI_MODEL,
            model_device=_get("MODEL_DEVICE", "cpu"),
            local_files_only=local_only_raw in {"1", "true", "yes", "on"},
            hmac_secret=_get("TP_MLE_HMAC_SECRET"),
            fact_extractor=(_get("FACT_EXTRACTOR", DEFAULT_FACT_EXTRACTOR) or DEFAULT_FACT_EXTRACTOR).strip().lower(),
            ollama_url=_get("OLLAMA_URL", DEFAULT_OLLAMA_URL) or DEFAULT_OLLAMA_URL,
            ollama_model=_get("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL) or DEFAULT_OLLAMA_MODEL,
            api_key=_get("TP_MLE_API_KEY"),
        )
