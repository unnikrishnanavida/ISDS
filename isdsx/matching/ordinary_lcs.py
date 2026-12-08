"""Ordinary LCS matcher adapter for the candidate core."""

from isdsx.core.utils import LCS


class OrdinaryLCS:
    """Candidate-core LCS adapter with the drop-in matcher signature."""

    def score(self, seq, pattern, precision=1.0, max_score=0.0):
        return LCS(seq, pattern, precision, max_score)

    def detail(self, seq, pattern, precision=1.0):
        rows, cols = len(seq), len(pattern)
        dp = [[0] * (cols + 1) for _ in range(rows + 1)]
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                if seq[i - 1] == pattern[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        matched = []
        i, j = rows, cols
        while i and j:
            if seq[i - 1] == pattern[j - 1]:
                matched.append(seq[i - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] >= dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        matched.reverse()
        matched_weight = float(dp[rows][cols])
        pattern_weight = float(cols)
        normalized = matched_weight / pattern_weight if pattern_weight else 0.0
        return {
            "matched_weight": matched_weight,
            "pattern_weight": pattern_weight,
            "normalized_score": float(precision) * normalized,
            "matched_tokens": [str(token) for token in matched],
            "token_weights": {str(token): 1.0 for token in matched},
            "precision": float(precision),
        }
