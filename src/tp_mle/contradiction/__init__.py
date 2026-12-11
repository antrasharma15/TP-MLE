"""NLI-based contradiction detection package for TP-MLE."""

from tp_mle.contradiction.detector import ContradictionDetector
from tp_mle.contradiction.nli_backend import (
    DEFAULT_NLI_MODEL_ID,
    BaseNLIBackend,
    HuggingFaceNLIBackend,
)
from tp_mle.contradiction.schemas import (
    ContradictionCheckResult,
    ContradictionReport,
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
