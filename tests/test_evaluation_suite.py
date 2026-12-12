"""Unit and reproducibility tests for the Phase 2 evaluation framework."""

from pathlib import Path

import pytest

from evaluation.backends import EvaluationMockEmbeddingBackend
from evaluation.baseline import ConventionalMemoryBaseline
from evaluation.metrics import (
    aggregate_records,
    score_scenario_output,
)
from evaluation.runner import run_evaluation
from evaluation.scenarios import build_evaluation_dataset
from evaluation.unseen_scenarios import build_unseen_validation_dataset


def test_dataset_has_at_least_30_valid_unique_scenarios() -> None:
    scenarios = build_evaluation_dataset()
    assert len(scenarios) == 34
    ids = [s.scenario_id for s in scenarios]
    assert len(set(ids)) == len(scenarios)

    categories = {s.category for s in scenarios}
    assert categories == {
        "stale_memory",
        "contradiction_handling",
        "memory_leakage",
        "temporal_decay",
    }
    for s in scenarios:
        assert s.ingest_steps
        assert s.query.strip()
        assert 0.0 <= s.risk_level <= 1.0
        assert 0.0 <= s.cost_of_checking <= 1.0
        assert s.top_k >= 1


def test_metrics_distinguish_confirmed_stale_errors_unverified_flags_and_empty_context() -> None:
    # 1. Correctly flagged unverified conflict must NOT count as a confirmed SMER error
    flagged_conflict = score_scenario_output(
        scenario_id="s1",
        category="contradiction_handling",
        system_name="TP-MLE",
        confirmed_facts=[],
        unverified_facts=["Our app uses React.", "We moved to Angular."],
        estimated_tokens=60,
        expected_confirmed_facts=(),
        expected_unverified_facts=("Our app uses React.", "We moved to Angular."),
        stale_forbidden_facts=("Our app uses React.",),
        irrelevant_leakage_facts=(),
        latency_ms=1.0,
    )
    assert flagged_conflict.stale_confirmed_hits == 0
    assert flagged_conflict.unverified_conflict_flagged is True
    assert flagged_conflict.strict_fcs == pytest.approx(1.0)
    assert flagged_conflict.expected_fact_recall == pytest.approx(1.0)

    # 2. Stale fact admitted as confirmed counts as SMER hit and breaks Strict FCS
    confirmed_stale = score_scenario_output(
        scenario_id="s2",
        category="stale_memory",
        system_name="Baseline",
        confirmed_facts=["Our app uses React.", "We moved to Angular."],
        unverified_facts=[],
        estimated_tokens=50,
        expected_confirmed_facts=("We moved to Angular.",),
        expected_unverified_facts=(),
        stale_forbidden_facts=("Our app uses React.",),
        irrelevant_leakage_facts=(),
        latency_ms=1.0,
    )
    assert confirmed_stale.stale_confirmed_hits == 1
    assert confirmed_stale.strict_fcs == pytest.approx(0.0)

    # 3. Short empty context when expected facts exist must yield TCE=0.0 and recall=0.0
    empty_miss = score_scenario_output(
        scenario_id="s3",
        category="memory_leakage",
        system_name="SystemX",
        confirmed_facts=[],
        unverified_facts=[],
        estimated_tokens=0,
        expected_confirmed_facts=("Our app uses Angular.",),
        expected_unverified_facts=(),
        stale_forbidden_facts=(),
        irrelevant_leakage_facts=(),
        latency_ms=1.0,
    )
    assert empty_miss.useful_token_ratio == pytest.approx(0.0)
    assert empty_miss.expected_fact_recall == pytest.approx(0.0)
    assert empty_miss.strict_fcs == pytest.approx(0.0)

    # 4. Aggregate scenario-level and item-level SMER and TLR calculations
    leak_hit = score_scenario_output(
        scenario_id="s4",
        category="memory_leakage",
        system_name="Baseline",
        confirmed_facts=["Our app uses Angular.", "I study microbiology."],
        unverified_facts=[],
        estimated_tokens=40,
        expected_confirmed_facts=("Our app uses Angular.",),
        expected_unverified_facts=(),
        stale_forbidden_facts=(),
        irrelevant_leakage_facts=("I study microbiology.",),
        latency_ms=2.0,
    )
    agg = aggregate_records([confirmed_stale, leak_hit], system_name="Baseline")
    assert agg.smer_scenario == pytest.approx(1.0)
    assert agg.smer_item == pytest.approx(1.0 / 4.0)
    assert agg.tlr_scenario == pytest.approx(1.0)
    assert agg.tlr_item == pytest.approx(1.0 / 4.0)


def test_baseline_ingests_and_retrieves_without_gating_or_decay(tmp_path: Path) -> None:
    baseline = ConventionalMemoryBaseline(
        tmp_path / "base.db",
        embedding_backend=EvaluationMockEmbeddingBackend(),
    )
    baseline.ingest("Our app uses React.", source="user")
    baseline.ingest("We moved to Angular.", source="user")
    baseline.ingest("I study microbiology.", source="user")

    out = baseline.retrieve_context("Help me write an Angular component.", top_k=5)
    assert out.unverified_facts == []
    assert "We moved to Angular." in out.confirmed_facts


def test_benchmark_runner_is_reproducible_and_generates_all_artifacts(
    tmp_path: Path,
) -> None:
    run1_dir = tmp_path / "run1"
    run2_dir = tmp_path / "run2"

    res1 = run_evaluation(output_dir=run1_dir, live=False)
    res2 = run_evaluation(output_dir=run2_dir, live=False)

    # Check reproducibility of deterministic metrics across independent runs
    for key in ("overall_baseline", "overall_tp_mle"):
        m1 = res1[key].model_dump()  # type: ignore[union-attr]
        m2 = res2[key].model_dump()  # type: ignore[union-attr]
        for field_name in (
            "scenario_count",
            "smer_scenario",
            "smer_item",
            "tlr_scenario",
            "tlr_item",
            "strict_fcs",
            "mean_expected_fact_recall",
            "tce_useful_token_ratio",
            "mean_prompt_tokens",
        ):
            assert m1[field_name] == pytest.approx(m2[field_name])

    artifacts = res1["artifacts"]
    assert isinstance(artifacts, dict)
    assert Path(artifacts["summary_json"]).exists()
    assert Path(artifacts["scenario_csv"]).exists()
    assert Path(artifacts["category_csv"]).exists()
    assert Path(artifacts["report_md"]).exists()
    assert len(artifacts["charts"]) == 4
    for chart_path in artifacts["charts"]:
        assert Path(chart_path).exists()
        assert Path(chart_path).stat().st_size > 0


def test_unseen_validation_dataset_is_disjoint_and_covers_all_categories() -> None:
    standard_ids = {s.scenario_id for s in build_evaluation_dataset()}
    unseen = build_unseen_validation_dataset()
    unseen_ids = [s.scenario_id for s in unseen]

    assert 20 <= len(unseen) <= 30
    assert len(set(unseen_ids)) == len(unseen_ids)
    assert standard_ids.isdisjoint(set(unseen_ids))

    categories = {s.category for s in unseen}
    assert categories == {
        "indirect_queries",
        "similar_distractors",
        "negation",
        "conflicting_memories",
        "cross_domain_leakage",
        "temporal_decay_validation",
    }
