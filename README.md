# TP-MLE: Temporal-Provenance Aware Memory Lifecycle Engine

**TP-MLE** is an academic Python middleware project for managing long-term memory in Large Language Model (LLM) agents.

Standard agent memory systems and vector RAG pipelines primarily retrieve memories based on semantic similarity alone. As a result, they often suffer from **stale memories** (outdated facts remaining active after updates), **cross-domain memory leakage** (irrelevant preferences or facts entering unrelated tasks), and **untracked provenance** (treating unreliable guesses the same as verified user or tool outputs).

TP-MLE addresses these gaps by treating every memory as an evolving belief whose validity depends on **time**, **source provenance**, **contradictions**, and **task relevance**.

---

## Capabilities (implemented)

Every memory gets a **belief score** and must pass three checks before it reaches the LLM prompt: *Is it still true? Does it fit this task? Is it safe to use, or should the agent check first?*

1. **Fact + provenance extraction** – local LLM (Ollama, `llama3.2`) extracts facts from free-form text in any language (falls back to the built-in rules if Ollama is not running); known technologies/IPs always map to the same slot. Each fact gets a slot key (e.g. `project.frontend_framework`), timestamp, source (`user` / `tool` / `agent_inference`) and source trust. (`extraction/`)
2. **Contradiction detection via NLI** – multilingual mDeBERTa NLI model (English, Hindi, 50+ languages) compares a new fact with active facts. (`contradiction/`)
3. **Bayesian invalidation** – `b' = b(1-r) / [b(1-r) + (1-b) r]` (tempered by NLI probability); below the threshold the old fact becomes `SUPERSEDED` and is never shown again, but stays in SQLite for audit. (`invalidation/`)
4. **Power-law temporal decay** – `belief(t) = trust(source) × (β / (β + t))^α`, t = days since last check; β per fact category from its half-life (default α = 2). (`decay/`)
5. **Learn from checks** – every confirmation / refutation / supersession updates source trust (Beta posterior) and each category's half-life (MLE on censored lifetimes); persisted to `<db>.calibration.json`. (`learning.py`)
6. **Task gate** – blocks true-but-irrelevant memories (Python preference in a Kotlin task). (`retrieval/task_gate.py`)
7. **Doubt check** – uses a memory directly only if `(1 - belief) × risk <= cost_of_checking`, otherwise puts it under *Unverified – confirm first*. (`retrieval/doubt_checker.py`)
8. **Hybrid retrieval** – ChromaDB similarity + keyword + SQLite filters. (`retrieval/hybrid_retriever.py`)
9. **Context builder + tamper-evident audit log** (HMAC) for every lifecycle event and every prompt built. (`context/`, `lifecycle/`)
10. **FastAPI middleware** (`api/main.py`) with optional **API-key security** (`TP_MLE_API_KEY` → header `X-API-Key`), **separate memory per user/company** (header `X-User-Id`), and `POST /answer`, where the local LLM answers using only TP-MLE's checked memories. **Streamlit dashboard** (`dashboard/app.py`).
11. **Evaluation** – 58 synthetic scenarios vs a conventional vector-RAG baseline (`evaluation/runner.py`) + public-benchmark adapter (`evaluation/public_benchmarks.py`, LongMemEval built in).

---

## Technology Stack

- **Language:** Python (target: Python 3.11)
- **Structured & Audit Storage:** SQLite (`sqlite3`)
- **Vector Store:** ChromaDB
- **Embeddings:** Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2`)
- **NLI Models:** Hugging Face Transformers (`mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`)
- **LLM:** Ollama (`llama3.2`, local and free) for fact extraction and answers
- English-only, smaller/faster models can be set in `.env` (see `.env.example`); set `MODEL_DEVICE=cuda` on a PC with an NVIDIA GPU
- **Middleware API:** FastAPI + Uvicorn
- **Monitoring Dashboard:** Streamlit

---

## Project Structure

```text
TP-MLE/
├── .env.example                     # Template for environment variables
├── .gitignore                       # Ignore rules for venvs, caches, DBs, and logs
├── README.md                        # Project overview and documentation
├── requirements.txt                 # Python dependencies
├── api/                             # FastAPI middleware endpoints
│   ├── __init__.py
│   └── main.py
├── dashboard/                       # Streamlit visualization & inspection dashboard
│   └── app.py
├── data/                            # Local runtime storage (gitignored)
│   ├── chroma/                      # Persistent ChromaDB vector store
│   ├── logs/                        # Audit and experiment logs
│   └── sqlite/                      # SQLite database files
├── evaluation/                      # Benchmarks and metric evaluation scripts
│   ├── __init__.py
│   └── README.md
├── src/
│   └── tp_mle/                      # Core TP-MLE middleware package
│       ├── __init__.py
│       ├── config.py                # Centralized configuration
│       ├── engine.py                # Main lifecycle & retrieval orchestrator
│       ├── context/                 # Context building & audit logging
│       │   ├── __init__.py
│       │   ├── audit_logger.py
│       │   └── context_builder.py
│       ├── extraction/              # Fact & provenance extraction
│       │   ├── __init__.py
│       │   └── fact_extractor.py
│       ├── learning.py              # Learn source trust + half-lives from checks
│       ├── contradiction/           # NLI contradiction detection
│       ├── invalidation/            # Bayesian belief update
│       ├── decay/                   # Power-law temporal decay
│       ├── lifecycle/               # Lifecycle audit store + schemas
│       ├── models/                  # Pydantic data schemas
│       │   ├── __init__.py
│       │   └── schemas.py
│       ├── retrieval/               # Hybrid retrieval & task-relevance gate
│       │   ├── __init__.py
│       │   ├── hybrid_retriever.py
│       │   └── task_gate.py
│       └── storage/                 # SQLite and ChromaDB persistence adapters
│           ├── __init__.py
│           ├── sqlite_store.py
│           └── vector_store.py
└── tests/                           # Unit and integration tests
    └── __init__.py
```

---

## Getting Started (Environment Setup)

1. **Create a virtual environment** (recommended: Python 3.11):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables**:
   ```powershell
   Copy-Item .env.example .env
   ```

---

## Running (Windows PowerShell, repo root)

```powershell
$env:PYTHONPATH = "src;."

# Tests (fast, mock models)
pytest -q --ignore=tests/test_live_models.py

# Local LLM (once): install Ollama from https://ollama.com, then
ollama pull llama3.2

# API  -> http://127.0.0.1:8000/docs
# Optional security: $env:TP_MLE_API_KEY = "choose-a-secret"  (then send header X-API-Key)
uvicorn api.main:app --reload

# Dashboard (read-only view of data/sqlite/tp_mle.db)
streamlit run dashboard/app.py

# Synthetic evaluation (add --live for real NLI + embedding models)
python -m evaluation.runner --dataset all --output-dir evaluation/results

# Public benchmark: download longmemeval_oracle.json from
# https://github.com/xiaowu0162/LongMemEval into data/benchmarks/, then
python -m evaluation.public_benchmarks --format longmemeval `
    --input data\benchmarks\longmemeval_oracle.json --limit 50 --live
```

Main API endpoints: `POST /memories/ingest`, `POST /context`, `POST /answer`, `GET /memories?status=`, `POST /memories/{id}/confirm|refute|refresh`, `GET /conflicts`, `POST /conflicts/{id}/resolve`, `GET /learning`, `GET /audit/lifecycle`, `GET /audit/retrieval`.

## Results (synthetic, offline mock models, 58 scenarios)

| System | Stale-Memory Error ↓ | Task Leakage ↓ | Factual Consistency ↑ | Fact Recall ↑ | Mean tokens |
|---|---:|---:|---:|---:|---:|
| Conventional vector-RAG baseline | 0.952 | 0.222 | 0.466 | 0.964 | 49.5 |
| TP-MLE | **0.095** | **0.167** | **0.879** | 0.964 | 75.7 |

TP-MLE uses ~53% more prompt tokens because it adds provenance/belief metadata and an *Unverified* section. Public-benchmark numbers (LongMemEval etc.) must be produced with `--live` on a machine with the models downloaded.

## Known limitations

- The evaluation scripts use the rule-based extractor so results are reproducible; the LLM extractor is used by the API.
- `llama3.2` (3B) on a CPU takes ~10–30 s per LLM call; a GPU or a larger model gives faster and better answers.
- Per-user memory uses one SQLite file per user; thousands of users would need a shared database with a user column.
- PersistBench / STALE / MemoryAgentBench need a one-time export to the common JSON case format described in `evaluation/public_benchmarks.py`.
- A refutation is counted both as "fact changed" and "source was wrong" when learning.
