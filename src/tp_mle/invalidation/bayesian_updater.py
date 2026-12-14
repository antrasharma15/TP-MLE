"""Experimental tempered Bayesian confidence updater for TP-MLE.

Mathematical model (experimental; assumptions require empirical validation):
    H          = existing memory is still valid
    P(H)       = existing_memory.confidence
    r          = source reliability (new_memory.source_trust or configured override)
    c          = NLI contradiction probability in [0, 1]
    O_prior    = P(H) / (1 - P(H))
    LR         = (1 - r) / r
    O_post     = O_prior * (LR ** c)
    P(H | E)   = O_post / (1 + O_post)

With a certain contradiction (c = 1) this is exactly the proposal's rule:
    b' = b(1 - r) / [ b(1 - r) + (1 - b) r ]
c < 1 tempers the update by the NLI model's own uncertainty.

Log-odds arithmetic with small epsilon clamping is used to prevent division by
zero and overflow when probabilities equal 0.0 or 1.0.

Note on repeated evidence:
    BayesianUpdater is stateless and evaluates one evidence item at a time.
    Deduplication of repeated identical evidence is deferred to a higher-level
    lifecycle or ingestion orchestrator.
"""

from collections.abc import Mapping
import math

from tp_mle.contradiction.schemas import ContradictionCheckResult, NLIRelation
from tp_mle.extraction.provenance import MemorySource, get_source_trust
from tp_mle.invalidation.schemas import BayesianUpdateResult
from tp_mle.models.schemas import Memory

DEFAULT_SUPERSEDING_THRESHOLD = 0.30
DEFAULT_EPSILON = 1e-9


def _validate_unit_interval(value: float, name: str) -> float:
    """Validate that a numeric value is finite and lies within [0.0, 1.0]."""
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}.")
    return float(value)


class BayesianUpdater:
    """Computes source-trust-weighted tempered Bayesian confidence updates.

    This class does not mutate Memory objects, change lifecycle statuses, or
    write to SQLite.
    """

    def __init__(
        self,
        superseding_threshold: float = DEFAULT_SUPERSEDING_THRESHOLD,
        trust_weights: Mapping[MemorySource | str, float] | None = None,
        epsilon: float = DEFAULT_EPSILON,
    ) -> None:
        self.superseding_threshold = _validate_unit_interval(
            superseding_threshold, "superseding_threshold"
        )
        if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
            raise ValueError(
                f"epsilon must be a finite float in (0.0, 0.5), got {epsilon!r}."
            )
        self.epsilon = float(epsilon)
        self.trust_weights = dict(trust_weights) if trust_weights is not None else None
        if self.trust_weights is not None:
            # Validate custom trust weights eagerly using existing provenance rules.
            for source_key in self.trust_weights:
                get_source_trust(source_key, self.trust_weights)

    def _resolve_source_reliability(self, new_memory: Memory) -> float:
        """Resolve source reliability from configured trust weights or memory provenance."""
        if self.trust_weights is not None:
            return get_source_trust(new_memory.source, self.trust_weights)
        return _validate_unit_interval(
            new_memory.source_trust, "new_memory.source_trust"
        )

    def _tempered_posterior(
        self,
        prior: float,
        reliability: float,
        contradiction_strength: float,
    ) -> float:
        """Compute P(H|E) stably in log-odds space with epsilon boundary clamping."""
        if contradiction_strength == 0.0:
            return prior

        p = min(max(prior, self.epsilon), 1.0 - self.epsilon)
        r = min(max(reliability, self.epsilon), 1.0 - self.epsilon)

        log_prior_odds = math.log(p) - math.log(1.0 - p)
        log_likelihood_ratio = math.log(1.0 - r) - math.log(r)
        log_posterior_odds = log_prior_odds + contradiction_strength * log_likelihood_ratio

        if log_posterior_odds >= 0.0:
            posterior = 1.0 / (1.0 + math.exp(-log_posterior_odds))
        else:
            exp_odds = math.exp(log_posterior_odds)
            posterior = exp_odds / (1.0 + exp_odds)

        return min(1.0, max(0.0, posterior))

    def update(
        self,
        existing_memory: Memory,
        new_memory: Memory,
        contradiction_result: ContradictionCheckResult,
    ) -> BayesianUpdateResult:
        """Evaluate one ContradictionCheckResult and return updated confidence metadata."""
        if contradiction_result.candidate_memory_id != existing_memory.memory_id:
            raise ValueError(
                "contradiction_result.candidate_memory_id "
                f"({contradiction_result.candidate_memory_id!r}) does not match "
                f"existing_memory.memory_id ({existing_memory.memory_id!r})."
            )
        if contradiction_result.new_memory_id != new_memory.memory_id:
            raise ValueError(
                "contradiction_result.new_memory_id "
                f"({contradiction_result.new_memory_id!r}) does not match "
                f"new_memory.memory_id ({new_memory.memory_id!r})."
            )

        prior = _validate_unit_interval(
            existing_memory.confidence, "existing_memory.confidence"
        )
        reliability = self._resolve_source_reliability(new_memory)
        contradiction_prob = _validate_unit_interval(
            contradiction_result.scores.contradiction,
            "contradiction_result.scores.contradiction",
        )

        if contradiction_result.relation != NLIRelation.CONTRADICTION:
            updated = prior
            explanation = (
                f"Confidence unchanged for NLI relation {contradiction_result.relation.value} "
                f"(confidence={prior:.4f})."
            )
        elif reliability <= 0.50:
            updated = prior
            explanation = (
                f"Source reliability (r={reliability:.4f}) is insufficient (<= 0.50) "
                f"to influence the Bayesian update; confidence remains {prior:.4f}."
            )
        else:
            updated = self._tempered_posterior(prior, reliability, contradiction_prob)
            explanation = (
                f"Applied tempered Bayesian update for CONTRADICTION "
                f"(prior={prior:.4f}, r={reliability:.4f}, c={contradiction_prob:.4f}) "
                f"-> updated={updated:.4f}."
            )

        confidence_change = updated - prior
        eligible = updated <= self.superseding_threshold

        return BayesianUpdateResult(
            existing_memory_id=existing_memory.memory_id,
            new_memory_id=new_memory.memory_id,
            relation=contradiction_result.relation,
            prior_confidence=prior,
            source_reliability=reliability,
            contradiction_probability=contradiction_prob,
            updated_confidence=updated,
            confidence_change=confidence_change,
            superseding_threshold=self.superseding_threshold,
            eligible_for_superseding=eligible,
            explanation=explanation,
        )
