"""Weighted LCS (Abstract alignment Phases 4-5).

Ordinary LCS counts every matching token equally. Weighted LCS instead sums the
IMPORTANCE (TF-IDF weight) of each matched token inside the DP recurrence, so
discriminative tokens dominate the match score.

The score is NORMALIZED by the pattern's total weight so that:
  * identical sequences / perfect subsequence match   -> normalized 1.0
  * no common tokens                                 -> normalized 0.0
  * high-information matched tokens                   -> higher score
  * common low-IDF tokens                             -> lower contribution

No NaN / inf is produced; unknown tokens receive a small defined default weight;
the DP is deterministic.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def _key(tok) -> str:
    return str(tok)


class WeightedLCS:
    """Weighted longest-common-subsequence scorer using token importance."""

    def __init__(self, token_weights: Optional[Dict[str, float]] = None,
                 default_weight: float = 0.1,
                 early_exit: bool = True):
        self._weights: Dict[str, float] = {
            _key(k): float(v) for k, v in (token_weights or {}).items()}
        self.default_weight = float(default_weight)
        self.early_exit = bool(early_exit)
        self._pattern_cache: Dict[Tuple, float] = {}

    # ------------------------------------------------------------------ API
    def weight_of(self, token) -> float:
        w = self._weights.get(_key(token))
        if w is None or w < 0:
            return self.default_weight
        return float(w)

    def pattern_weight(self, pattern) -> float:
        key = tuple(pattern)
        if key not in self._pattern_cache:
            self._pattern_cache[key] = sum(self.weight_of(t) for t in pattern)
        return self._pattern_cache[key]

    def score(self, seq, pattern, precision: float = 1.0,
              max_score: float = 0.0) -> float:
        """Drop-in replacement for LCS(seq, pattern, precision, max_score).

        Returns precision * normalized_weighted_lcs in [0, precision].
        """
        if self.early_exit and precision < max_score:
            return 0.0
        if not pattern or not seq:
            return 0.0
        p_w = self.pattern_weight(pattern)
        if p_w == 0.0:
            return 0.0
        matched_weight, _ = self._dp(seq, pattern)
        normalized = min(1.0, max(0.0, matched_weight / p_w))
        return float(precision) * normalized

    def detail(self, seq, pattern, precision: float = 1.0) -> Dict[str, Any]:
        """Full evidence record: matched tokens + weights + normalized score.

        Used by the explainability layer.
        """
        if not pattern or not seq:
            return self._empty_detail(precision)
        matched_weight, matched = self._dp(seq, pattern)
        p_w = self.pattern_weight(pattern)
        normalized = (matched_weight / p_w) if p_w else 0.0
        used = {_key(t): self.weight_of(t) for t in matched}
        return {
            "matched_weight": float(matched_weight),
            "pattern_weight": float(p_w),
            "normalized_score": float(precision) * min(1.0, max(0.0, normalized)),
            "matched_tokens": [_key(t) for t in matched],
            "token_weights": used,
            "precision": float(precision),
        }

    # ------------------------------------------------------------- internal
    def _dp(self, seq, pattern) -> Tuple[float, List]:
        """Weighted DP; returns (matched_weight, matched_tokens)."""
        m, n = len(seq), len(pattern)
        dp = [[0.0] * (n + 1) for _ in range(m + 1)]
        for i in range(1, m + 1):
            row = dp[i]
            prev = dp[i - 1]
            s = seq[i - 1]
            for j in range(1, n + 1):
                if s == pattern[j - 1]:
                    row[j] = prev[j - 1] + self.weight_of(s)
                else:
                    row[j] = prev[j] if prev[j] >= row[j - 1] else row[j - 1]
        matched_weight = dp[m][n]
        matched = []
        i, j = m, n
        while i > 0 and j > 0:
            if seq[i - 1] == pattern[j - 1]:
                matched.append(seq[i - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] >= dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        matched.reverse()
        return matched_weight, matched

    @staticmethod
    def _empty_detail(precision: float) -> Dict[str, Any]:
        return {"matched_weight": 0.0, "pattern_weight": 0.0,
                "normalized_score": 0.0, "matched_tokens": [],
                "token_weights": {}, "precision": float(precision)}


def make_weighted_lcs(token_weights: Dict[str, float],
                      default_weight: float = 0.1) -> WeightedLCS:
    """Build a WeightedLCS from a token -> weight map (e.g. TfidfWeights)."""
    return WeightedLCS(token_weights, default_weight=default_weight)