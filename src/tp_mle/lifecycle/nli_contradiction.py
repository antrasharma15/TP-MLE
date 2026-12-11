"""Re-exports TP-MLE's NLI contradiction detection components from tp_mle.contradiction."""

from tp_mle.contradiction import (
    DEFAULT_NLI_MODEL_ID,
    BaseNLIBackend,
    ContradictionCheckResult,
    ContradictionDetector,
    ContradictionReport,
    HuggingFaceNLIBackend,
    NLIPrediction,
    NLIRelation,
    NLIScores,
)

__all__ = [
    "BaseNLIBackend",
    "ContradictionCheckResult",
    "ContradictionDetector",
    "ContradictionReport",
    "DEFAULT_NLI_MODEL_ID",
    "HuggingFaceNLIBackend",
    "NLIPrediction",
    "NLIRelation",
    "NLIScores",
]
