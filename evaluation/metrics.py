"""Operational evaluation metric calculators for TP-MLE Phase 2."""

from statistics import mean, median
from typing import Any

from pydantic import BaseModel, Field

from tp_mle.context.context_builder import _normalize_fact_key
from tp_mle.context.token_counter import ApproximateTokenCounter, BaseTokenCounter


class ScenarioEvaluationRecord(BaseModel):
    """Per-scenario evaluation outcome for one system (Baseline or TP-MLE)."""

    scenario_id: str
    category: str
    system_name: str
    confirmed_facts: list[str] = Field(default_factory=list)
    unverified_facts: list[str] = Field(default_factory=list)
    stale_confirmed_hits: int = 0
    stale_applicable: bool = False
    unverified_conflict_flagged: bool = False
    irrelevant_leakage_hits: int = 0
    leakage_applicable: bool = False
    strict_fcs: float = Field(..., ge=0.0, le=1.0)
    expected_fact_recall: float | None = None
    useful_token_ratio: float = Field(..., ge=0.0, le=1.0)
    estimated_tokens: int = Field(..., ge=0)
    useful_tokens: int = Field(..., ge=0)
    wasted_tokens: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)
    stored_confidence_preserved: bool | None = None


class AggregateMetrics(BaseModel):
    """Aggregated scenario-level and item-level metrics across a set of runs."""

    system_name: str
    scenario_count: int
    smer_scenario: float
    smer_item: float
    unverified_conflict_rate: float
    tlr_scenario: float
    tlr_item: float
    strict_fcs: float
    mean_expected_fact_recall: float
    tce_useful_token_ratio: float
    mean_prompt_tokens: float
    token_reduction_vs_baseline: float | None = None
    mean_latency_ms: float
    median_latency_ms: float
    p95_latency_ms: float


def score_scenario_output(
    *,
    scenario_id: str,
    category: str,
    system_name: str,
    confirmed_facts: list[str],
    unverified_facts: list[str],
    estimated_tokens: int,
    expected_confirmed_facts: tuple[str, ...],
    expected_unverified_facts: tuple[str, ...],
    stale_forbidden_facts: tuple[str, ...],
    irrelevant_leakage_facts: tuple[str, ...],
    latency_ms: float,
    stored_confidence_preserved: bool | None = None,
    token_counter: BaseTokenCounter | None = None,
) -> ScenarioEvaluationRecord:
    """Compute per-scenario SMER, TLR, Strict FCS, recall, and TCE components."""
    counter = token_counter if token_counter is not None else ApproximateTokenCounter()

    norm_confirmed = [_normalize_fact_key(f) for f in confirmed_facts]
    norm_unverified = [_normalize_fact_key(f) for f in unverified_facts]
    confirmed_set = set(norm_confirmed)
    unverified_set = set(norm_unverified)
    all_context_set = confirmed_set | unverified_set

    exp_conf_set = {_normalize_fact_key(f) for f in expected_confirmed_facts}
    exp_unver_set = {_normalize_fact_key(f) for f in expected_unverified_facts}
    exp_all_set = exp_conf_set | exp_unver_set
    stale_set = {_normalize_fact_key(f) for f in stale_forbidden_facts}
    leak_set = {_normalize_fact_key(f) for f in irrelevant_leakage_facts}

    stale_confirmed_hits = sum(1 for f in norm_confirmed if f in stale_set)
    unverified_flagged = bool(exp_unver_set) and exp_unver_set.issubset(unverified_set)

    # Irrelevant leakage counts anywhere in rendered context (confirmed or unverified)
    irrelevant_hits = sum(
        1 for f in [*norm_confirmed, *norm_unverified] if f in leak_set
    )

    strict_fcs = (
        1.0
        if (
            exp_conf_set.issubset(confirmed_set)
            and exp_unver_set.issubset(unverified_set)
            and stale_confirmed_hits == 0
            and irrelevant_hits == 0
        )
        else 0.0
    )

    recall: float | None = None
    if exp_all_set:
        matched_expected = len(exp_all_set & all_context_set)
        recall = matched_expected / len(exp_all_set)

    # Useful tokens count only expected relevant facts actually present in context
    useful_token_count = 0
    for fact_text in [*confirmed_facts, *unverified_facts]:
        if _normalize_fact_key(fact_text) in exp_all_set:
            useful_token_count += counter.count_tokens(fact_text)

    useful_token_count = min(useful_token_count, estimated_tokens)
    wasted_tokens = max(0, estimated_tokens - useful_token_count)

    if estimated_tokens > 0:
        useful_ratio = useful_token_count / estimated_tokens
    elif not exp_all_set:
        # Empty context when zero memories were expected (e.g., pure distractor query)
        useful_ratio = 1.0
    else:
        # Empty context when facts WERE expected -> 0.0 useful token efficiency
        useful_ratio = 0.0

    return ScenarioEvaluationRecord(
        scenario_id=scenario_id,
        category=category,
        system_name=system_name,
        confirmed_facts=confirmed_facts,
        unverified_facts=unverified_facts,
        stale_confirmed_hits=stale_confirmed_hits,
        stale_applicable=bool(stale_set),
        unverified_conflict_flagged=unverified_flagged,
        irrelevant_leakage_hits=irrelevant_hits,
        leakage_applicable=bool(leak_set),
        strict_fcs=strict_fcs,
        expected_fact_recall=recall,
        useful_token_ratio=useful_ratio,
        estimated_tokens=estimated_tokens,
        useful_tokens=useful_token_count,
        wasted_tokens=wasted_tokens,
        latency_ms=latency_ms,
        stored_confidence_preserved=stored_confidence_preserved,
    )


def aggregate_records(
    records: list[ScenarioEvaluationRecord],
    *,
    system_name: str,
    baseline_mean_tokens: float | None = None,
) -> AggregateMetrics:
    """Aggregate scenario-level and item-level metrics cleanly."""
    if not records:
        raise ValueError("Cannot aggregate empty scenario records.")

    stale_scenarios = [r for r in records if r.stale_applicable]
    smer_scenario = (
        sum(1 for r in stale_scenarios if r.stale_confirmed_hits > 0)
        / len(stale_scenarios)
        if stale_scenarios
        else 0.0
    )

    total_confirmed_items = sum(len(r.confirmed_facts) for r in records)
    total_stale_confirmed_items = sum(r.stale_confirmed_hits for r in records)
    smer_item = (
        total_stale_confirmed_items / total_confirmed_items
        if total_confirmed_items > 0
        else 0.0
    )

    expected_unver_scenarios = [r for r in records if r.unverified_conflict_flagged]
    unverified_rate = len(expected_unver_scenarios) / len(records)

    leak_scenarios = [r for r in records if r.leakage_applicable]
    tlr_scenario = (
        sum(1 for r in leak_scenarios if r.irrelevant_leakage_hits > 0)
        / len(leak_scenarios)
        if leak_scenarios
        else 0.0
    )

    total_rendered_items = sum(
        len(r.confirmed_facts) + len(r.unverified_facts) for r in records
    )
    total_leak_items = sum(r.irrelevant_leakage_hits for r in records)
    tlr_item = (
        total_leak_items / total_rendered_items if total_rendered_items > 0 else 0.0
    )

    strict_fcs = mean(r.strict_fcs for r in records)
    recalls = [r.expected_fact_recall for r in records if r.expected_fact_recall is not None]
    mean_recall = mean(recalls) if recalls else 1.0
    tce_ratio = mean(r.useful_token_ratio for r in records)
    mean_tokens = mean(r.estimated_tokens for r in records)

    token_reduction: float | None = None
    if baseline_mean_tokens is not None and baseline_mean_tokens > 0.0:
        token_reduction = (baseline_mean_tokens - mean_tokens) / baseline_mean_tokens

    latencies = sorted(r.latency_ms for r in records)
    p95_idx = min(len(latencies) - 1, int(0.95 * (len(latencies) - 1)))

    return AggregateMetrics(
        system_name=system_name,
        scenario_count=len(records),
        smer_scenario=smer_scenario,
        smer_item=smer_item,
        unverified_conflict_rate=unverified_rate,
        tlr_scenario=tlr_scenario,
        tlr_item=tlr_item,
        strict_fcs=strict_fcs,
        mean_expected_fact_recall=mean_recall,
        tce_useful_token_ratio=tce_ratio,
        mean_prompt_tokens=mean_tokens,
        token_reduction_vs_baseline=token_reduction,
        mean_latency_ms=mean(latencies),
        median_latency_ms=median(latencies),
        p95_latency_ms=latencies[p95_idx],
    )


def summarize_by_category(
    records: list[ScenarioEvaluationRecord],
    *,
    baseline_by_category: dict[str, AggregateMetrics] | None = None,
) -> dict[str, AggregateMetrics]:
    """Compute AggregateMetrics grouped by scenario category."""
    categories = sorted({r.category for r in records})
    system_name = records[0].system_name if records else "unknown"
    grouped: dict[str, AggregateMetrics] = {}
    for cat in categories:
        cat_records = [r for r in records if r.category == cat]
        base_tokens = (
            baseline_by_category[cat].mean_prompt_tokens
            if baseline_by_category and cat in baseline_by_category
            else None
        )
        grouped[cat] = aggregate_records(
            cat_records,
            system_name=system_name,
            baseline_mean_tokens=base_tokens,
        )
    return grouped


def to_markdown_comparison_table(
    overall_baseline: AggregateMetrics,
    overall_tp_mle: AggregateMetrics,
    category_baseline: dict[str, AggregateMetrics],
    category_tp_mle: dict[str, AggregateMetrics],
) -> str:
    """Format overall and per-category metric tables as Markdown."""
    lines: list[str] = [
        "### Overall Comparison",
        "",
        "| System | SMER (Scen.) ↓ | SMER (Item) ↓ | TLR (Scen.) ↓ | TLR (Item) ↓ | Factual Consistency (Strict FCS) ↑ | Fact Recall ↑ | TCE Ratio ↑ | Mean Tokens | Token Red. | Mean Lat. (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for agg in (overall_baseline, overall_tp_mle):
        red = (
            f"{agg.token_reduction_vs_baseline * 100:.1f}%"
            if agg.token_reduction_vs_baseline is not None
            else "—"
        )
        lines.append(
            f"| {agg.system_name} | {agg.smer_scenario:.3f} | {agg.smer_item:.3f} | "
            f"{agg.tlr_scenario:.3f} | {agg.tlr_item:.3f} | {agg.strict_fcs:.3f} | "
            f"{agg.mean_expected_fact_recall:.3f} | {agg.tce_useful_token_ratio:.3f} | "
            f"{agg.mean_prompt_tokens:.1f} | {red} | {agg.mean_latency_ms:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Category Breakdown",
            "",
            "| Category | System | SMER (Scen.) ↓ | TLR (Scen.) ↓ | Strict FCS ↑ | Fact Recall ↑ | TCE Ratio ↑ | Mean Tokens |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for cat in sorted(category_tp_mle):
        for agg in (category_baseline[cat], category_tp_mle[cat]):
            lines.append(
                f"| {cat} | {agg.system_name} | {agg.smer_scenario:.3f} | {agg.tlr_scenario:.3f} | "
                f"{agg.strict_fcs:.3f} | {agg.mean_expected_fact_recall:.3f} | "
                f"{agg.tce_useful_token_ratio:.3f} | {agg.mean_prompt_tokens:.1f} |"
            )

    return "\n".join(lines)
