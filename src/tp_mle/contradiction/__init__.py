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
from tp_mle.contradiction.slot_policy import (
    DEFAULT_SLOT_CARDINALITIES,
    SlotCardinality,
    SlotPolicyRegistry,
)

__all__ = [
    "BaseNLIBackend",
    "ContradictionCheckResult",
    "ContradictionDetector",
    "ContradictionReport",
    "DEFAULT_NLI_MODEL_ID",
    "DEFAULT_SLOT_CARDINALITIES",
    "HuggingFaceNLIBackend",
    "NLIPrediction",
    "NLIRelation",
    "NLIScores",
    "SlotCardinality",
    "SlotPolicyRegistry",
]
