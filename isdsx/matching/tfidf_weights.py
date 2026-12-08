"""TF-IDF token importance weights (Abstract alignment Phase 3).

Fits a TF-IDF vectorizer on TRAINING sequences only and exposes a
token -> importance-weight map. Common tokens get low weight; discriminative
high-IDF tokens get high weight. This weight map feeds the Weighted LCS scorer.

CRITICAL: fit on training data only. Fitting on the test set would leak labels.
"""
from __future__ import annotations

from typing import Dict, Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfWeights:
    """Token importance weights computed once from training sequences."""

    def __init__(self, default_weight: float = 0.1,
                 sublinear_tf: bool = True,
                 min_df: int = 1, max_features: Optional[int] = None):
        self.default_weight = float(default_weight)
        self.vectorizer = TfidfVectorizer(
            token_pattern=r"\S+", sublinear_tf=sublinear_tf,
            min_df=min_df, max_features=max_features)
        self._weights: Dict[str, float] = {}
        self._fitted = False

    def fit(self, train_seqs) -> "TfidfWeights":
        """Fit on the training sequences (list of token lists)."""
        docs = [" ".join(str(t) for t in seq) for seq in train_seqs]
        self.vectorizer.fit(docs)
        vocab = self.vectorizer.vocabulary_  # token string -> column index
        idf = self.vectorizer.idf_          # per-column IDF
        # Normalize IDF to a [0,1]-ish weight relative to max IDF so the
        # weighted scorer has a bounded contribution basis.
        max_idf = float(np.max(idf)) if len(idf) else 1.0
        for tok, col in vocab.items():
            self._weights[str(tok)] = float(idf[col]) / max_idf
        self._fitted = True
        return self

    def get(self, token, default: Optional[float] = None) -> float:
        """Return the weight for a token (string or int); known tokens only."""
        return self._weights.get(str(token),
                                 self.default_weight if default is None else default)

    def __getitem__(self, token) -> float:
        return self.get(token)

    def token_weights(self) -> Dict[str, float]:
        return dict(self._weights)

    def top_tokens(self, k: int = 10) -> list:
        ranked = sorted(self._weights.items(), key=lambda kv: -kv[1])
        return [(t, float(w)) for t, w in ranked[:k]]

    def fitted(self) -> bool:
        return self._fitted