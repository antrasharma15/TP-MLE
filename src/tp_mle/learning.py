"""Learn source trust and per-category change rates from confirmations/corrections.

Source trust: Beta-Bernoulli posterior mean. The prior is the configured default
trust worth ``prior_strength`` pseudo-observations; every confirmation counts as a
success and every refutation as a failure for the memory's original source.

Change rate: every check gives a censored observation of a fact's lifetime under
the power-law survival S(t) = (beta / (beta + t)) ** alpha:
    confirmed at t days  -> survived:  log S(t)
    refuted/superseded   -> changed:   log(1 - S(t))
beta is fitted by maximum likelihood over a log grid and reported as a half-life.
The default half-life enters as ``prior_strength`` pseudo-observations (half
survived, half changed at h), so a few checks move it smoothly instead of jumping.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from tp_mle.decay.temporal_decay import DEFAULT_DECAY_ALPHA, beta_from_half_life
from tp_mle.extraction.provenance import DEFAULT_SOURCE_TRUST, MemorySource, validate_source

DEFAULT_PRIOR_STRENGTH = 10.0
_MIN_TRUST, _MAX_TRUST = 0.05, 0.99
# ponytail: 200-point log grid for beta (0.5d..20y); swap for Newton steps if precision matters.
_BETA_GRID = [0.5 * (14600.0 ** (i / 199)) for i in range(200)]


class OnlineCalibrator:
    """Online estimates of trust(source) and half-life(category)."""

    def __init__(
        self,
        prior_strength: float = DEFAULT_PRIOR_STRENGTH,
        alpha: float = DEFAULT_DECAY_ALPHA,
    ) -> None:
        if not math.isfinite(prior_strength) or prior_strength <= 0.0:
            raise ValueError(f"prior_strength must be > 0, got {prior_strength!r}.")
        self.prior_strength = float(prior_strength)
        self.alpha = float(alpha)
        # source -> [confirmations, refutations]
        self.source_counts: dict[str, list[int]] = {}
        # category -> list of (elapsed_days, changed)
        self.change_obs: dict[str, list[tuple[float, bool]]] = {}

    # ---- source trust -------------------------------------------------
    def observe_source(self, source: MemorySource | str, correct: bool) -> None:
        key = validate_source(source).value
        counts = self.source_counts.setdefault(key, [0, 0])
        counts[0 if correct else 1] += 1

    def trust(self, source: MemorySource | str) -> float:
        src = validate_source(source)
        prior = DEFAULT_SOURCE_TRUST[src]
        ok, bad = self.source_counts.get(src.value, [0, 0])
        a = prior * self.prior_strength + ok
        b = (1.0 - prior) * self.prior_strength + bad
        return min(_MAX_TRUST, max(_MIN_TRUST, a / (a + b)))

    def trust_weights(self) -> dict[MemorySource, float]:
        return {src: self.trust(src) for src in MemorySource}

    # ---- change rate --------------------------------------------------
    def observe_change(self, category: str, elapsed_days: float, changed: bool) -> None:
        if not math.isfinite(elapsed_days) or elapsed_days < 0.0:
            return
        self.change_obs.setdefault(category.strip().lower(), []).append(
            (float(elapsed_days), bool(changed))
        )

    def half_life(self, category: str, default_half_life: float) -> float:
        obs = self.change_obs.get(category.strip().lower())
        if not obs:
            return default_half_life
        w_prior = self.prior_strength / 2.0
        a = self.alpha

        def loglik(beta: float) -> float:
            def log_s(t: float) -> float:
                return a * (math.log(beta) - math.log(beta + t))

            def log_1ms(t: float) -> float:
                return math.log(max(1e-12, -math.expm1(log_s(t))))

            total = w_prior * (log_s(default_half_life) + log_1ms(default_half_life))
            for t, changed in obs:
                total += log_1ms(t) if changed else log_s(t)
            return total

        best_beta = max(_BETA_GRID, key=loglik)
        return best_beta * (2.0 ** (1.0 / a) - 1.0)

    def learned_half_lives(self, defaults: dict[str, float]) -> dict[str, float]:
        return {cat: self.half_life(cat, h) for cat, h in defaults.items()}

    # ---- persistence --------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "prior_strength": self.prior_strength,
            "alpha": self.alpha,
            "source_counts": self.source_counts,
            "change_obs": {k: [list(o) for o in v] for k, v in self.change_obs.items()},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OnlineCalibrator":
        cal = cls(data.get("prior_strength", DEFAULT_PRIOR_STRENGTH), data.get("alpha", DEFAULT_DECAY_ALPHA))
        cal.source_counts = {k: list(v) for k, v in data.get("source_counts", {}).items()}
        cal.change_obs = {
            k: [(float(t), bool(c)) for t, c in v] for k, v in data.get("change_obs", {}).items()
        }
        return cal

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, alpha: float = DEFAULT_DECAY_ALPHA) -> "OnlineCalibrator":
        p = Path(path)
        if not p.exists():
            return cls(alpha=alpha)
        return cls.from_dict(json.loads(p.read_text(encoding="utf-8")))


__all__ = ["OnlineCalibrator", "beta_from_half_life"]
