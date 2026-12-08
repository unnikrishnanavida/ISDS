"""Small contracts for token weights and rule matching."""

from typing import Protocol, Any


class RuleMatcher(Protocol):
    def score(self, seq, pattern, precision: float = 1.0,
              max_score: float = 0.0) -> float:
        """Return a precision-weighted normalized rule score."""


class TokenWeightProvider(Protocol):
    def fit(self, sequences) -> Any:
        """Fit weights from permitted training sequences."""

    def get(self, token, default=None) -> float:
        """Return the weight for a known or unseen token."""

    def token_weights(self) -> dict[str, float]:
        """Return a defensive copy of the token-weight map."""
