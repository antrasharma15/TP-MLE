"""Run Baseline vs TP-MLE on public long-term-memory benchmarks.

Every benchmark is first converted to one common JSON case format, then both
systems ingest the same turns and build a context for the same question:

    {
      "id": "...", "category": "...",
      "turns": [{"text": "...", "source": "user", "date": "2023-05-20T02:21:00"}],
      "query": "...", "query_date": "2023-06-01T10:00:00",
      "task_domain": null,
      "answer": "Angular",            # must appear in context       -> Answer Hit
      "stale_answers": ["React"],     # must NOT be confirmed context -> Stale Error
      "leak_terms": [],               # must NOT appear in context    -> Leakage
      "evidence": ["..."]             # turns holding the answer      -> Evidence Recall
    }

Evidence Recall is LongMemEval's own retrieval metric (recall of the turns marked
``has_answer``). It is the fair score for memory systems: Answer Hit only works
when the answer text is literally stored, which fails for computed answers such as
"7 days" in temporal-reasoning questions.

Built-in converter: LongMemEval (``longmemeval_s.json`` / ``longmemeval_m.json`` /
``longmemeval_oracle.json`` from https://github.com/xiaowu0162/LongMemEval).
PersistBench, STALE and MemoryAgentBench: export them to the common format
above (``--format cases``); their task-specific fields map directly onto
``answer`` / ``stale_answers`` / ``leak_terms``.

Usage (Windows PowerShell):
    python -m evaluation.public_benchmarks --format longmemeval `
        --input data\\benchmarks\\longmemeval_oracle.json `
        --types knowledge-update,temporal-reasoning --limit 50 --live
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from statistics import mean
import tempfile
import time
import uuid
from typing import Any

from evaluation.backends import build_backends
from evaluation.baseline import ConventionalMemoryBaseline
from tp_mle.engine import LifecycleEngine
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import ChromaVectorStore

DEFAULT_LME_TYPES = ("knowledge-update", "temporal-reasoning")


@dataclass
class BenchmarkCase:
    id: str
    category: str
    turns: list[dict[str, Any]]
    query: str
    query_date: datetime | None
    answer: str
    stale_answers: list[str] = field(default_factory=list)
    leak_terms: list[str] = field(default_factory=list)
    task_domain: str | None = None
    evidence: list[str] = field(default_factory=list)


def _parse_date(raw: str | None) -> datetime | None:
    if not raw:
        return None
    for fmt in ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def load_longmemeval(path: Path, types: tuple[str, ...]) -> list[BenchmarkCase]:
    """Convert LongMemEval items: user turns of every haystack session become ingest turns."""
    items = json.loads(path.read_text(encoding="utf-8"))
    cases: list[BenchmarkCase] = []
    for item in items:
        if types and item.get("question_type") not in types:
            continue
        turns: list[dict[str, Any]] = []
        evidence: list[str] = []
        for date, session in zip(item["haystack_dates"], item["haystack_sessions"]):
            for turn in session:
                if turn.get("role") == "user":
                    turns.append({"text": turn["content"], "source": "user", "date": date})
                    if turn.get("has_answer"):
                        evidence.append(turn["content"])
        cases.append(
            BenchmarkCase(
                id=str(item["question_id"]),
                category=item["question_type"],
                turns=turns,
                query=item["question"],
                query_date=_parse_date(item.get("question_date")),
                answer=str(item["answer"]),
                evidence=evidence,
            )
        )
    return cases


def load_cases(path: Path) -> list[BenchmarkCase]:
    """Load the common format (JSON list or JSONL)."""
    text = path.read_text(encoding="utf-8").strip()
    rows = json.loads(text) if text.startswith("[") else [json.loads(l) for l in text.splitlines() if l]
    return [
        BenchmarkCase(
            id=str(r["id"]),
            category=r.get("category", "default"),
            turns=r["turns"],
            query=r["query"],
            query_date=_parse_date(r.get("query_date")),
            answer=str(r.get("answer", "")),
            stale_answers=list(r.get("stale_answers", [])),
            leak_terms=list(r.get("leak_terms", [])),
            task_domain=r.get("task_domain"),
            evidence=list(r.get("evidence", [])),
        )
        for r in rows
    ]


def _contains(text: str, term: str) -> bool:
    term = term.strip().lower()
    return bool(term) and bool(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text.lower()))


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _evidence_recall(case: BenchmarkCase, facts: list[str]) -> float | None:
    """Share of evidence turns from which at least one fact reached the context."""
    if not case.evidence:
        return None
    nfacts = [_norm(f) for f in facts if f.strip()]
    hits = sum(1 for e in case.evidence if any(f in _norm(e) for f in nfacts))
    return hits / len(case.evidence)


def _score(
    case: BenchmarkCase, context: str, confirmed: str, facts: list[str], ms: float
) -> dict[str, Any]:
    return {
        "evidence_recall": _evidence_recall(case, facts),
        "answer_hit": _contains(context, case.answer) if case.answer else None,
        "stale_error": any(_contains(confirmed, s) for s in case.stale_answers) if case.stale_answers else None,
        "leakage": any(_contains(context, t) for t in case.leak_terms) if case.leak_terms else None,
        "latency_ms": ms,
        "context_chars": len(context),
    }


def run_case(case: BenchmarkCase, embed, nli, tmp: Path, top_k: int) -> dict[str, dict[str, Any]]:
    # Baseline
    t = time.perf_counter()
    base = ConventionalMemoryBaseline(tmp / f"b_{uuid.uuid4().hex}.db", embedding_backend=embed)
    for turn in case.turns:
        base.ingest(turn["text"], source=turn.get("source", "user"), timestamp=_parse_date(turn.get("date")))
    out = base.retrieve_context(case.query, top_k=top_k)
    base_res = _score(
        case, out.context_text, out.context_text, out.confirmed_facts, (time.perf_counter() - t) * 1000
    )

    # TP-MLE
    t = time.perf_counter()
    store = SQLiteMemoryStore(tmp / f"t_{uuid.uuid4().hex}.db")
    engine = LifecycleEngine(
        store=store,
        vector_store=ChromaVectorStore(embedding_backend=embed, collection_name=f"pb_{uuid.uuid4().hex}"),
        nli_backend=nli,
    )
    for turn in case.turns:
        engine.ingest(turn["text"], source=turn.get("source", "user"), timestamp=_parse_date(turn.get("date")))
    wf = engine.retrieve_context(
        case.query, task_domain=case.task_domain, top_k=top_k, current_time=case.query_date
    )
    ctx = wf.built_context
    confirmed = "\n".join(e.fact for e in ctx.included_confirmed)
    facts = [e.fact for e in [*ctx.included_confirmed, *ctx.included_unverified]]
    tp_res = _score(case, ctx.context_text, confirmed, facts, (time.perf_counter() - t) * 1000)
    return {"Conventional Baseline": base_res, "TP-MLE": tp_res}


def summarize(results: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    summary: dict[str, dict[str, float | None]] = {}
    for system in ("Conventional Baseline", "TP-MLE"):
        rows = [r[system] for r in results]

        def rate(key: str) -> float | None:
            vals = [r[key] for r in rows if r[key] is not None]
            return sum(vals) / len(vals) if vals else None

        summary[system] = {
            "evidence_recall": rate("evidence_recall"),
            "answer_hit_rate": rate("answer_hit"),
            "stale_error_rate": rate("stale_error"),
            "leakage_rate": rate("leakage"),
            "mean_latency_ms": mean(r["latency_ms"] for r in rows) if rows else None,
            "mean_context_chars": mean(r["context_chars"] for r in rows) if rows else None,
        }
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Baseline vs TP-MLE on public memory benchmarks.")
    ap.add_argument("--format", choices=["longmemeval", "cases"], required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--types", default=",".join(DEFAULT_LME_TYPES), help="LongMemEval question types (comma-separated, empty = all).")
    ap.add_argument("--limit", type=int, default=0, help="Max cases (0 = all).")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--live", action="store_true", help="Use real NLI + embedding models (needed for real data).")
    ap.add_argument("--output", type=Path, default=Path("evaluation/results_public"))
    args = ap.parse_args(argv)

    types = tuple(t for t in args.types.split(",") if t)
    cases = load_longmemeval(args.input, types) if args.format == "longmemeval" else load_cases(args.input)
    if args.limit:
        cases = cases[: args.limit]
    embed, nli = build_backends(live=args.live)

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, case in enumerate(cases, 1):
            res = run_case(case, embed, nli, Path(tmp), args.top_k)
            results.append({"id": case.id, "category": case.category, **res})
            print(f"[{i}/{len(cases)}] {case.id} ({case.category}) "
                  f"evidence base={res['Conventional Baseline']['evidence_recall']} tp={res['TP-MLE']['evidence_recall']} | "
                  f"answer base={res['Conventional Baseline']['answer_hit']} tp={res['TP-MLE']['answer_hit']}", flush=True)

    summary = summarize(results)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "per_case.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
