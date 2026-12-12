"""Evaluation and benchmarking package for TP-MLE."""

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from evaluation.backends import (
    EvaluationMockEmbeddingBackend,
    EvaluationMockNLIBackend,
    build_backends,
)
from evaluation.baseline import BaselineContextOutput, ConventionalMemoryBaseline
from evaluation.metrics import (
    AggregateMetrics,
    ScenarioEvaluationRecord,
    aggregate_records,
    score_scenario_output,
    summarize_by_category,
)
from evaluation.scenarios import (
    EvaluationScenario,
    IngestStep,
    ResolutionStep,
    build_evaluation_dataset,
)

__all__ = [
    "AggregateMetrics",
    "BaselineContextOutput",
    "ConventionalMemoryBaseline",
    "EvaluationMockEmbeddingBackend",
    "EvaluationMockNLIBackend",
    "EvaluationScenario",
    "IngestStep",
    "ResolutionStep",
    "ScenarioEvaluationRecord",
    "aggregate_records",
    "build_backends",
    "build_evaluation_dataset",
    "score_scenario_output",
    "summarize_by_category",
]
