"""Hybrid retrieval, task-relevance gating, and doubt checking for TP-MLE."""

from tp_mle.retrieval.doubt_checker import (
    DEFAULT_COST_OF_CHECKING,
    DEFAULT_RISK_LEVEL,
    DoubtChecker,
)
from tp_mle.retrieval.hybrid_retriever import (
    DEFAULT_CONFIDENCE_WEIGHT,
    DEFAULT_KEYWORD_WEIGHT,
    DEFAULT_RELEVANCE_WEIGHT,
    DEFAULT_SEMANTIC_WEIGHT,
    HybridRetriever,
    compute_keyword_score,
)
from tp_mle.retrieval.schemas import (
    DoubtAction,
    DoubtCheckResult,
    RetrievalQuery,
    RetrievalResult,
    RetrievedMemoryItem,
    TaskGateDecision,
)
from tp_mle.retrieval.task_gate import (
    DEFAULT_COMPATIBLE_DOMAINS,
    DEFAULT_CROSS_DOMAIN_RELEVANCE_THRESHOLD,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_TASK_RELEVANCE,
    TaskRelevanceGate,
)

__all__ = [
    "DEFAULT_COMPATIBLE_DOMAINS",
    "DEFAULT_CONFIDENCE_WEIGHT",
    "DEFAULT_COST_OF_CHECKING",
    "DEFAULT_CROSS_DOMAIN_RELEVANCE_THRESHOLD",
    "DEFAULT_KEYWORD_WEIGHT",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MIN_TASK_RELEVANCE",
    "DEFAULT_RELEVANCE_WEIGHT",
    "DEFAULT_RISK_LEVEL",
    "DEFAULT_SEMANTIC_WEIGHT",
    "DoubtAction",
    "DoubtCheckResult",
    "DoubtChecker",
    "HybridRetriever",
    "RetrievalQuery",
    "RetrievalResult",
    "RetrievedMemoryItem",
    "TaskGateDecision",
    "TaskRelevanceGate",
    "compute_keyword_score",
]
