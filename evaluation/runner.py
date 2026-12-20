"""Reproducible Phase 2 evaluation runner for Baseline vs. TP-MLE."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import sys
import tempfile
import time
import uuid

import pandas as pd

from evaluation.backends import build_backends
from evaluation.baseline import ConventionalMemoryBaseline
from evaluation.charts import generate_all_charts
from evaluation.metrics import (
    AggregateMetrics,
    ScenarioEvaluationRecord,
    aggregate_records,
    score_scenario_output,
    summarize_by_category,
    to_markdown_comparison_table,
)
from evaluation.scenarios import (
    EvaluationScenario,
    build_evaluation_dataset,
    scenario_timestamp,
)
from evaluation.unseen_scenarios import build_unseen_validation_dataset
from tp_mle.context.context_builder import _normalize_fact_key
from tp_mle.context.token_counter import ApproximateTokenCounter
from tp_mle.decay.temporal_decay import DEFAULT_DOMAIN_HALF_LIVES, TemporalDecayCalculator
from tp_mle.engine import LifecycleEngine
from tp_mle.extraction.fact_extractor import FactExtractor
from tp_mle.invalidation.bayesian_updater import BayesianUpdater
from tp_mle.lifecycle import LifecycleAuditLogger, SQLiteLifecycleAuditStore
from tp_mle.storage.sqlite_store import SQLiteMemoryStore
from tp_mle.storage.vector_store import (
    BaseEmbeddingBackend,
    ChromaVectorStore,
    StructuredEmbeddingFormatter,
)
from tp_mle.contradiction.nli_backend import BaseNLIBackend

DEFAULT_RESULTS_DIR = Path("evaluation/results")


def _execute_tp_mle_resolutions(
    engine: LifecycleEngine,
    store: SQLiteMemoryStore,
    scenario: EvaluationScenario,
    *,
    strict_resolution: bool = True,
) -> None:
    """Apply explicit lifecycle resolution/refutation/refresh steps defined in a scenario."""
    for step in scenario.resolution_steps:
        step_ts = scenario_timestamp(step.day_offset)
        norm_target = _normalize_fact_key(step.target_fact)
        matching_memories = [
            m
            for m in store.list_active_memories()
            if _normalize_fact_key(m.fact) == norm_target
        ]
        if not matching_memories:
            if not strict_resolution:
                continue
            raise RuntimeError(
                f"Scenario {scenario.scenario_id!r} could not find active target fact {step.target_fact!r}."
            )
        target_mem = matching_memories[0]

        if step.action in ("resolve_first_conflict", "resolve_latest_conflict"):
            conflicts = store.list_unresolved_conflicts(memory_id=target_mem.memory_id)
            if not conflicts:
                if not strict_resolution:
                    continue
                raise RuntimeError(
                    f"Scenario {scenario.scenario_id!r} expected unresolved conflict for {step.target_fact!r}."
                )
            # list_unresolved_conflicts returns created_at DESC (latest first, oldest last)
            chosen = (
                conflicts[-1]
                if step.action == "resolve_first_conflict"
                else conflicts[0]
            )
            engine.resolve_conflict(
                chosen.conflict_id,
                target_mem.memory_id,
                source=step.source,
                resolved_at=step_ts,
            )
        elif step.action == "refute_fact":
            engine.refute_memory(
                target_mem.memory_id, source=step.source, refuted_at=step_ts
            )
        elif step.action == "refresh_fact":
            engine.refresh_verification(target_mem.memory_id, verified_at=step_ts)
        else:
            raise ValueError(f"Unsupported resolution step action: {step.action!r}")


def _run_scenario_baseline(
    scenario: EvaluationScenario,
    *,
    embedding_backend: BaseEmbeddingBackend,
    token_counter: ApproximateTokenCounter,
    tmp_dir: Path,
) -> ScenarioEvaluationRecord:
    db_path = tmp_dir / f"baseline_{scenario.scenario_id}.db"
    baseline = ConventionalMemoryBaseline(
        db_path,
        embedding_backend=embedding_backend,
        fact_extractor=FactExtractor(),
        token_counter=token_counter,
        max_tokens=scenario.max_tokens,
    )

    t_start = time.perf_counter()
    for step in scenario.ingest_steps:
        baseline.ingest(
            step.text,
            source=step.source,
            timestamp=scenario_timestamp(step.day_offset),
        )
    output = baseline.retrieve_context(
        scenario.query,
        top_k=scenario.top_k,
        max_tokens=scenario.max_tokens,
    )
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    return score_scenario_output(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        system_name="Conventional Baseline",
        confirmed_facts=output.confirmed_facts,
        unverified_facts=output.unverified_facts,
        estimated_tokens=output.estimated_tokens,
        expected_confirmed_facts=scenario.expected_confirmed_facts,
        expected_unverified_facts=scenario.expected_unverified_facts,
        stale_forbidden_facts=scenario.stale_forbidden_facts,
        irrelevant_leakage_facts=scenario.irrelevant_leakage_facts,
        latency_ms=elapsed_ms,
        token_counter=token_counter,
    )


def _run_scenario_tp_mle(
    scenario: EvaluationScenario,
    *,
    embedding_backend: BaseEmbeddingBackend,
    nli_backend: BaseNLIBackend,
    token_counter: ApproximateTokenCounter,
    tmp_dir: Path,
    strict_resolution: bool = True,
    use_structured_embeddings: bool = False,
) -> ScenarioEvaluationRecord:
    db_path = tmp_dir / f"tp_mle_{scenario.scenario_id}.db"
    store = SQLiteMemoryStore(db_path)
    vector_store = ChromaVectorStore(
        embedding_backend=embedding_backend,
        collection_name=f"eval_{uuid.uuid4().hex}",
        embedding_formatter=(
            StructuredEmbeddingFormatter() if use_structured_embeddings else None
        ),
    )
    engine = LifecycleEngine(
        store=store,
        vector_store=vector_store,
        nli_backend=nli_backend,
        bayesian_updater=BayesianUpdater(
            superseding_threshold=scenario.superseding_threshold
        ),
        lifecycle_audit_logger=LifecycleAuditLogger(
            store=SQLiteLifecycleAuditStore(db_path),
            hmac_secret="eval-benchmark-secret",
        ),
        hmac_secret="eval-benchmark-secret",
    )

    t_start = time.perf_counter()
    for step in scenario.ingest_steps:
        engine.ingest(
            step.text,
            source=step.source,
            timestamp=scenario_timestamp(step.day_offset),
        )
    if scenario.resolution_steps:
        _execute_tp_mle_resolutions(
        engine, store, scenario, strict_resolution=strict_resolution
    )

    workflow_res = engine.retrieve_context(
        scenario.query,
        task_domain=scenario.task_domain,
        top_k=scenario.top_k,
        max_tokens=scenario.max_tokens,
        risk_level=scenario.risk_level,
        cost_of_checking=scenario.cost_of_checking,
        current_time=scenario_timestamp(scenario.query_day_offset),
    )
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    # Verify stored Memory.confidence was not overwritten by temporal decay
    stored_preserved: bool | None = None
    if scenario.check_stored_confidence_preserved:
        stored_preserved = True
        all_active = {
            _normalize_fact_key(m.fact): m for m in store.list_active_memories()
        }
        for fact_text, expected_c0 in scenario.check_stored_confidence_preserved:
            mem = all_active.get(_normalize_fact_key(fact_text))
            if mem is None or not math.isclose(mem.confidence, expected_c0, abs_tol=1e-9):
                stored_preserved = False
                break

    built = workflow_res.built_context
    return score_scenario_output(
        scenario_id=scenario.scenario_id,
        category=scenario.category,
        system_name="TP-MLE",
        confirmed_facts=[e.fact for e in built.included_confirmed],
        unverified_facts=[e.fact for e in built.included_unverified],
        estimated_tokens=built.estimated_tokens,
        expected_confirmed_facts=scenario.expected_confirmed_facts,
        expected_unverified_facts=scenario.expected_unverified_facts,
        stale_forbidden_facts=scenario.stale_forbidden_facts,
        irrelevant_leakage_facts=scenario.irrelevant_leakage_facts,
        latency_ms=elapsed_ms,
        stored_confidence_preserved=stored_preserved,
        token_counter=token_counter,
    )


def run_evaluation(
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    live: bool = False,
    dataset: str = "standard",
    use_structured_embeddings: bool = False,
) -> dict[str, object]:
    """Run all evaluation scenarios on Baseline and TP-MLE and export artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if dataset == "standard":
        scenarios = build_evaluation_dataset()
        strict_res = True
    elif dataset == "validation":
        scenarios = build_unseen_validation_dataset()
        strict_res = False
    elif dataset == "all":
        scenarios = (*build_evaluation_dataset(), *build_unseen_validation_dataset())
        strict_res = False
    else:
        raise ValueError(f"Unsupported evaluation dataset: {dataset!r}.")
    embedding_backend, nli_backend = build_backends(live=live)
    token_counter = ApproximateTokenCounter()

    base_records: list[ScenarioEvaluationRecord] = []
    tp_records: list[ScenarioEvaluationRecord] = []

    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_path = Path(tmp_root)
        for scenario in scenarios:
            base_records.append(
                _run_scenario_baseline(
                    scenario,
                    embedding_backend=embedding_backend,
                    token_counter=token_counter,
                    tmp_dir=tmp_path,
                )
            )
            tp_records.append(
                _run_scenario_tp_mle(
                    scenario,
                    embedding_backend=embedding_backend,
                    nli_backend=nli_backend,
                    token_counter=token_counter,
                    tmp_dir=tmp_path,
                    strict_resolution=strict_res,
                    use_structured_embeddings=use_structured_embeddings,
                )
            )

    overall_base = aggregate_records(
        base_records, system_name="Conventional Baseline"
    )
    overall_tp = aggregate_records(
        tp_records,
        system_name="TP-MLE",
        baseline_mean_tokens=overall_base.mean_prompt_tokens,
    )

    cat_base = summarize_by_category(base_records)
    cat_tp = summarize_by_category(tp_records, baseline_by_category=cat_base)

    # Export scenario-level CSV
    all_rows = [r.model_dump() for r in [*base_records, *tp_records]]
    scenario_csv = output_dir / "scenario_results.csv"
    pd.DataFrame(all_rows).to_csv(scenario_csv, index=False)

    # Export category summary CSV
    cat_rows = [
        {"category": cat, **agg.model_dump()}
        for cat in sorted(cat_tp)
        for agg in (cat_base[cat], cat_tp[cat])
    ]
    category_csv = output_dir / "category_summary.csv"
    pd.DataFrame(cat_rows).to_csv(category_csv, index=False)

    # Generate PNG charts via Pillow (zero extra installs required)
    chart_paths = generate_all_charts(
        charts_dir=output_dir / "charts",
        overall_base=overall_base,
        overall_tp=overall_tp,
        cat_base=cat_base,
        cat_tp=cat_tp,
        base_records=base_records,
        tp_records=tp_records,
    )

    reproducibility = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "mode": "live_models" if live else "offline_deterministic",
        "scenario_count": len(scenarios),
        "token_counter": "ApproximateTokenCounter(chars_per_token=4.0)",
        "decay_half_lives_days": DEFAULT_DOMAIN_HALF_LIVES,
    }

    summary_payload = {
        "reproducibility": reproducibility,
        "overall": {
            "baseline": overall_base.model_dump(),
            "tp_mle": overall_tp.model_dump(),
        },
        "by_category": {
            cat: {
                "baseline": cat_base[cat].model_dump(),
                "tp_mle": cat_tp[cat].model_dump(),
            }
            for cat in sorted(cat_tp)
        },
        "scenarios": all_rows,
    }
    summary_json = output_dir / "summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Write Markdown report
    table_md = to_markdown_comparison_table(
        overall_base, overall_tp, cat_base, cat_tp
    )
    report_lines = [
        "# TP-MLE Phase 2 Evaluation Report",
        "",
        "## Reproducibility Metadata",
        "",
        f"- **Evaluated at (UTC):** `{reproducibility['evaluated_at_utc']}`",
        f"- **Mode:** `{reproducibility['mode']}`",
        f"- **Scenarios evaluated:** `{len(scenarios)}`",
        f"- **Python / Platform:** `{reproducibility['python_version']}` / `{reproducibility['platform']}`",
        "",
        "## Results",
        "",
        table_md,
        "",
        "## Methodological Limitations",
        "",
        f"- **Synthetic benchmark:** All {len(scenarios)} scenarios are deterministic synthetic cases; public-benchmark results come from `evaluation/public_benchmarks.py` (LongMemEval).",
        "- **Simplified baseline:** The conventional baseline is a deliberately simplified vector/keyword pipeline without lifecycle management and does not represent every production RAG or agent-memory system.",
        (
            f"- **Live models:** Real NLI (`{getattr(nli_backend, 'model_id', '?')}`) and embedding (`{getattr(embedding_backend, 'model_id', '?')}`) models were used; their errors are part of these results."
            if live
            else "- **Mock backends (offline mode):** Offline runs test lifecycle logic independently of real NLI/embedding model errors; run with `--live` for real-model results."
        ),
        "- **Module 2 negated-fact boundary:** Negated statements like `'Our application does not use React.'` currently receive `slot_key='general.fact'`, so same-slot contradiction detection does not pair them with `project.frontend_framework`.",
        "",
    ]
    report_md = output_dir / "report.md"
    report_md.write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "overall_baseline": overall_base,
        "overall_tp_mle": overall_tp,
        "category_baseline": cat_base,
        "category_tp_mle": cat_tp,
        "base_records": base_records,
        "tp_records": tp_records,
        "artifacts": {
            "summary_json": str(summary_json),
            "scenario_csv": str(scenario_csv),
            "category_csv": str(category_csv),
            "report_md": str(report_md),
            "charts": [str(p) for p in chart_paths],
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run TP-MLE Phase 2 evaluation.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Directory to write CSV, JSON, Markdown, and PNG artifacts.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Use live SentenceTransformer and HuggingFace NLI models instead of deterministic offline mocks.",
    )
    parser.add_argument(
        "--dataset",
        choices=("standard", "validation", "all"),
        default="standard",
        help="Select 'standard' (34), 'validation' (24 unseen), or 'all' (58).",
    )
    parser.add_argument(
        "--structured-embeddings",
        action="store_true",
        help="Enable StructuredEmbeddingFormatter for TP-MLE (Phase 3.3).",
    )
    args = parser.parse_args(argv)
    result = run_evaluation(
        output_dir=args.output_dir,
        live=args.live,
        dataset=args.dataset,
        use_structured_embeddings=args.structured_embeddings,
    )
    print(to_markdown_comparison_table(
        result["overall_baseline"],  # type: ignore[arg-type]
        result["overall_tp_mle"],  # type: ignore[arg-type]
        result["category_baseline"],  # type: ignore[arg-type]
        result["category_tp_mle"],  # type: ignore[arg-type]
    ))


if __name__ == "__main__":
    main(sys.argv[1:])
