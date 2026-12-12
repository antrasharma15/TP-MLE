"""Offline-capable token counting abstractions for ContextBuilder."""

from abc import ABC, abstractmethod
import math


class BaseTokenCounter(ABC):
    """Abstract interface for counting tokens in rendered prompt text."""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Estimate or compute the token count for the given text."""


class ApproximateTokenCounter(BaseTokenCounter):
    """Deterministic zero-dependency heuristic token counter.

    Uses character-based estimation ``ceil(len(text) / chars_per_token)`` so
    ContextBuilder can enforce budgets offline without downloading tokenizer models.
    """

    def __init__(self, chars_per_token: float = 4.0) -> None:
        if not math.isfinite(chars_per_token) or chars_per_token <= 0.0:
            raise ValueError(
                f"chars_per_token must be a finite float > 0.0, got {chars_per_token!r}."
            )
        self.chars_per_token = float(chars_per_token)

    def count_tokens(self, text: str) -> int:
        """Return an upper-bound integer token estimate for text."""
        if not text:
            return 0
        return int(math.ceil(len(text) / self.chars_per_token))
