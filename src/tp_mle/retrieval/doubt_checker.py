"""Experimental doubt-check gate for TP-MLE retrieval.

Decision rule:
    (1 - belief) * risk <= cost_of_checking

Important caveat:
    In this module, ``effective_confidence`` from Module 5 is used as a proxy
    for ``belief``. This inequality is an experimental decision heuristic for
    balancing error severity against verification friction, not a calibrated
    probability of factual staleness.
"""

import math

from tp_mle.retrieval.schemas import DoubtAction, DoubtCheckResult

DEFAULT_RISK_LEVEL = 0.50
DEFAULT_COST_OF_CHECKING = 0.25


def _validate_unit_float(value: float, name: str) -> float:
    """Validate that a numeric input is finite and within [0.0, 1.0]."""
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}.")
    return float(value)


class DoubtChecker:
    """Evaluates whether a gated memory can be used directly or needs verification."""

    def __init__(
        self,
        default_risk: float = DEFAULT_RISK_LEVEL,
        default_cost_of_checking: float = DEFAULT_COST_OF_CHECKING,
    ) -> None:
        self.default_risk = _validate_unit_float(default_risk, "default_risk")
        self.default_cost_of_checking = _validate_unit_float(
            default_cost_of_checking, "default_cost_of_checking"
        )

    def check(
        self,
        belief: float,
        *,
        risk: float | None = None,
        cost_of_checking: float | None = None,
    ) -> DoubtCheckResult:
        """Evaluate ``(1 - belief) * risk <= cost_of_checking``."""
        validated_belief = _validate_unit_float(belief, "belief")
        validated_risk = (
            self.default_risk
            if risk is None
            else _validate_unit_float(risk, "risk")
        )
        validated_cost = (
            self.default_cost_of_checking
            if cost_of_checking is None
            else _validate_unit_float(cost_of_checking, "cost_of_checking")
        )

        expected_error_cost = min(
            1.0, max(0.0, (1.0 - validated_belief) * validated_risk)
        )
        passes_check = expected_error_cost <= validated_cost

        if passes_check:
            action = DoubtAction.USE_DIRECTLY
            explanation = (
                f"Expected error cost ({expected_error_cost:.4f}) <= "
                f"cost_of_checking ({validated_cost:.4f}) for belief={validated_belief:.4f}, "
                f"risk={validated_risk:.4f}; safe to use directly."
            )
        else:
            action = DoubtAction.VERIFY_BEFORE_USE
            explanation = (
                f"Expected error cost ({expected_error_cost:.4f}) > "
                f"cost_of_checking ({validated_cost:.4f}) for belief={validated_belief:.4f}, "
                f"risk={validated_risk:.4f}; verification required before use."
            )

        return DoubtCheckResult(
            belief=validated_belief,
            risk=validated_risk,
            cost_of_checking=validated_cost,
            expected_error_cost=expected_error_cost,
            passes_check=passes_check,
            action=action,
            explanation=explanation,
        )
