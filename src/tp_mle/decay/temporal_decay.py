"""Dynamic domain-specific power-law temporal decay for TP-MLE.

Formula (as in the project proposal):
    belief(t) = C0 * ( beta / (beta + t) ) ** alpha
where C0 starts as trust(source) and t = days since last check.

Each category is configured by its half-life h (days until belief halves);
beta is derived so that belief(h) = C0 / 2:
    beta = h / (2 ** (1 / alpha) - 1)
Half-lives can be learned online from confirmations/refutations
(see tp_mle.learning.OnlineCalibrator).

Calculations are read-only and stateless: stored Memory.confidence and SQLite
records are never overwritten when evaluating effective confidence.
"""

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import math

from tp_mle.decay.schemas import TemporalDecayResult
from tp_mle.models.schemas import Memory

_SECONDS_PER_DAY = 86_400.0
DEFAULT_CATEGORY = "general"
DEFAULT_DECAY_ALPHA = 2.0

DEFAULT_DOMAIN_HALF_LIVES: dict[str, float] = {
    "temporary_deadline": 7.0,
    "network_config": 7.0,
    "project_status": 30.0,
    "technology_stack": 90.0,
    "work_preferences": 180.0,
    "stable_preferences": 365.0,
    "general": 180.0,
}

DEFAULT_DOMAIN_ALIASES: dict[str, str] = {
    "engineering": "technology_stack",
    "preferences": "work_preferences",
    "project": "project_status",
    "personal": "stable_preferences",
    "general": "general",
}

DEFAULT_SLOT_KEY_CATEGORIES: dict[str, str] = {
    "project.deadline": "temporary_deadline",
    "network.active_ip": "network_config",
    "project.frontend_framework": "technology_stack",
    "project.status": "project_status",
}


def _validate_positive_finite(value: float, name: str) -> float:
    """Validate that a numeric parameter is finite and strictly greater than zero."""
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite float > 0.0, got {value!r}.")
    return float(value)


def _validate_unit_interval(value: float, name: str) -> float:
    """Validate that a confidence value is finite and lies within [0.0, 1.0]."""
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be a finite float in [0.0, 1.0], got {value!r}.")
    return float(value)


def beta_from_half_life(half_life_days: float, alpha: float = DEFAULT_DECAY_ALPHA) -> float:
    """beta such that (beta / (beta + h)) ** alpha == 0.5."""
    return half_life_days / (2.0 ** (1.0 / alpha) - 1.0)


def normalize_utc_datetime(ts: datetime) -> datetime:
    """Normalize naive datetimes as UTC and convert aware datetimes to UTC."""
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


class TemporalDecayCalculator:
    """Stateless calculator for dynamic domain-specific temporal decay."""

    def __init__(
        self,
        domain_half_lives: Mapping[str, float] | None = None,
        domain_aliases: Mapping[str, str] | None = None,
        slot_key_categories: Mapping[str, str] | None = None,
        default_category: str = DEFAULT_CATEGORY,
        alpha: float = DEFAULT_DECAY_ALPHA,
    ) -> None:
        self.alpha = _validate_positive_finite(alpha, "alpha")
        merged_half_lives = dict(DEFAULT_DOMAIN_HALF_LIVES)
        if domain_half_lives is not None:
            for key, value in domain_half_lives.items():
                normalized_key = key.strip().lower()
                if not normalized_key:
                    raise ValueError("Decay category names must be non-empty.")
                merged_half_lives[normalized_key] = _validate_positive_finite(
                    value, f"half_life[{normalized_key!r}]"
                )

        self.domain_half_lives: dict[str, float] = {
            k: _validate_positive_finite(v, f"half_life[{k!r}]")
            for k, v in merged_half_lives.items()
        }

        normalized_default = default_category.strip().lower()
        if normalized_default not in self.domain_half_lives:
            raise ValueError(
                f"default_category {default_category!r} has no configured half-life."
            )
        self.default_category = normalized_default

        raw_aliases = (
            DEFAULT_DOMAIN_ALIASES if domain_aliases is None else domain_aliases
        )
        self.domain_aliases: dict[str, str] = {
            k.strip().lower(): v.strip().lower() for k, v in raw_aliases.items()
        }

        raw_slots = (
            DEFAULT_SLOT_KEY_CATEGORIES
            if slot_key_categories is None
            else slot_key_categories
        )
        self.slot_key_categories: dict[str, str] = {
            k.strip().lower(): v.strip().lower() for k, v in raw_slots.items()
        }

    def resolve_decay_category(self, memory: Memory) -> tuple[str, float]:
        """Resolve (decay_category, half_life_days) with slot-key precedence."""
        slot_key = memory.slot_key.strip().lower()
        domain = memory.domain.strip().lower()

        # 1. Slot-key mapping takes precedence over domain aliases.
        if slot_key in self.slot_key_categories:
            mapped_slot_category = self.slot_key_categories[slot_key]
            if mapped_slot_category in self.domain_half_lives:
                return mapped_slot_category, self.domain_half_lives[mapped_slot_category]

        # 2. Domain aliases map existing extractor domains to decay categories.
        if domain in self.domain_aliases:
            aliased_category = self.domain_aliases[domain]
            if aliased_category in self.domain_half_lives:
                return aliased_category, self.domain_half_lives[aliased_category]

        # 3. Direct canonical category name match.
        if domain in self.domain_half_lives:
            return domain, self.domain_half_lives[domain]

        # 4. Fallback to configured default ('general').
        return self.default_category, self.domain_half_lives[self.default_category]

    @staticmethod
    def select_reference_timestamp(
        memory: Memory,
        last_verified_at: datetime | None = None,
    ) -> datetime | None:
        """Select reference timestamp: explicit override > memory.last_verified_at > memory.timestamp."""
        if last_verified_at is not None:
            return last_verified_at
        if memory.last_verified_at is not None:
            return memory.last_verified_at
        return memory.timestamp

    @staticmethod
    def calculate_elapsed_days(
        reference_timestamp: datetime | None,
        current_time: datetime | None = None,
    ) -> tuple[float, datetime | None, datetime, bool]:
        """Compute non-negative elapsed days and normalized UTC timestamps.

        Returns (elapsed_days, normalized_ref_ts, normalized_eval_ts, was_clamped_future).
        """
        eval_ts = normalize_utc_datetime(
            current_time if current_time is not None else datetime.now(timezone.utc)
        )
        if reference_timestamp is None:
            return 0.0, None, eval_ts, False

        ref_ts = normalize_utc_datetime(reference_timestamp)
        delta_seconds = (eval_ts - ref_ts).total_seconds()
        if delta_seconds < 0.0:
            return 0.0, ref_ts, eval_ts, True

        return delta_seconds / _SECONDS_PER_DAY, ref_ts, eval_ts, False

    def compute_effective_confidence(
        self,
        memory: Memory,
        current_time: datetime | None = None,
        last_verified_at: datetime | None = None,
    ) -> TemporalDecayResult:
        """Dynamically compute effective decayed confidence without mutating inputs."""
        original_confidence = _validate_unit_interval(
            memory.confidence, "memory.confidence"
        )
        decay_category, half_life_days = self.resolve_decay_category(memory)
        decay_beta = beta_from_half_life(half_life_days, self.alpha)

        raw_ref_ts = self.select_reference_timestamp(
            memory, last_verified_at=last_verified_at
        )
        elapsed_days, ref_ts, eval_ts, clamped_future = self.calculate_elapsed_days(
            raw_ref_ts, current_time=current_time
        )

        if ref_ts is None:
            effective_confidence = original_confidence
            confidence_drop = 0.0
            explanation = (
                f"Reference timestamp missing for memory '{memory.memory_id}'; "
                f"applied no decay (confidence={original_confidence:.4f}, "
                f"category='{decay_category}', half_life={half_life_days:.1f}d)."
            )
        else:
            effective_confidence = min(
                1.0,
                max(
                    0.0,
                    original_confidence
                    * (decay_beta / (decay_beta + elapsed_days)) ** self.alpha,
                ),
            )
            confidence_drop = effective_confidence - original_confidence
            if clamped_future:
                explanation = (
                    f"Reference timestamp is in the future relative to evaluation time; "
                    f"clamped elapsed_days to 0.0 (confidence={effective_confidence:.4f}, "
                    f"category='{decay_category}', half_life={half_life_days:.1f}d)."
                )
            else:
                explanation = (
                    f"Applied power-law decay over {elapsed_days:.2f} days "
                    f"for category '{decay_category}' (half_life={half_life_days:.1f}d, "
                    f"beta={decay_beta:.3f}, alpha={self.alpha:.3f}): "
                    f"{original_confidence:.4f} -> {effective_confidence:.4f}."
                )

        return TemporalDecayResult(
            memory_id=memory.memory_id,
            domain=memory.domain,
            decay_category=decay_category,
            original_confidence=original_confidence,
            effective_confidence=effective_confidence,
            confidence_drop=confidence_drop,
            half_life_days=half_life_days,
            decay_alpha=self.alpha,
            decay_beta=decay_beta,
            reference_timestamp=ref_ts,
            evaluation_timestamp=eval_ts,
            elapsed_days=elapsed_days,
            explanation=explanation,
        )

    def compute_batch(
        self,
        memories: Sequence[Memory],
        current_time: datetime | None = None,
    ) -> list[TemporalDecayResult]:
        """Compute temporal decay across a batch of memories at a consistent instant."""
        eval_time = (
            current_time if current_time is not None else datetime.now(timezone.utc)
        )
        return [
            self.compute_effective_confidence(memory, current_time=eval_time)
            for memory in memories
        ]
