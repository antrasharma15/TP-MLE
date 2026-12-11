# TP-MLE: Temporal-Provenance Aware Memory Lifecycle Engine

**TP-MLE** is an academic Python middleware project for managing long-term memory in Large Language Model (LLM) agents.

Standard agent memory systems and vector RAG pipelines primarily retrieve memories based on semantic similarity alone. As a result, they often suffer from **stale memories** (outdated facts remaining active after updates), **cross-domain memory leakage** (irrelevant preferences or facts entering unrelated tasks), and **untracked provenance** (treating unreliable guesses the same as verified user or tool outputs).

TP-MLE addresses these gaps by treating every memory as an evolving belief whose validity depends on **time**, **source provenance**, **contradictions**, and **task relevance**.

---

## Planned Capabilities

1. **Fact and Provenance Extraction** – Extract structured facts, slot keys, timestamps, and source metadata (e.g., user statement, tool output, agent inference).
2. **Contradiction Detection via NLI** – Use Natural Language Inference (NLI) models to detect semantic conflicts between incoming and existing memories.
3. **Source-Trust-Weighted Bayesian Confidence Updates** – Adjust memory belief scores dynamically using source reliability when corroborating or contradicting evidence arrives.
4. **Time-Based Confidence Decay** – Apply temporal decay to confidence scores so unverified older memories lose certainty over time.
5. **Task-Relevance Gating** – Filter out memories that do not fit the current task domain before prompt construction to prevent cross-domain leakage.
6. **Hybrid Memory Retrieval** – Combine vector similarity search (ChromaDB) with structured SQLite filtering (status, slot keys, belief thresholds, and provenance).
7. **Context Building and Audit Logging** – Assemble safe LLM prompt context (including verification/doubt checks for low-belief memories) and maintain an auditable lifecycle log.
8. **Streamlit Dashboard** – Interactive UI for inspecting stored memories, provenance, belief decay curves, superseded records, and audit trails.

---

## Technology Stack

- **Language:** Python (target: Python 3.11)
- **Structured & Audit Storage:** SQLite (`sqlite3`)
- **Vector Store:** ChromaDB
- **Embeddings:** Sentence Transformers
- **NLI Models:** Hugging Face Transformers (with PyTorch)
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
│       ├── lifecycle/               # NLI contradiction, Bayesian update, temporal decay
│       │   ├── __init__.py
│       │   ├── bayesian_update.py
│       │   ├── nli_contradiction.py
│       │   └── temporal_decay.py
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

## Project Status

- **Current Phase:** Project scaffolding and environment verification complete.
- **Next Steps:** Confirm Python runtime version / virtual environment setup, finalize data schemas (`src/tp_mle/models/schemas.py`), and build incrementally module by module.
