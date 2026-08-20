"""Feature engineering pipeline (Showcase Phase 2).

Builds several legitimate representations of the sequence data:
  - token presence (binary CountVectorizer)
  - token frequency (CountVectorizer)
  - TF-IDF
  - sequence length / token-diversity statistics

Feature selection (chi2 / mutual-information) is applied INSIDE a scikit-learn
Pipeline that is fit ONLY on training data, preventing leakage. Every
transformer exposes a ``fit_transform(train)`` / ``transform(test)`` contract so
the same evaluation protocol applies to all representations and models.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.pipeline import Pipeline


def _tokenized(docs) -> List[str]:
    """doc = list of tokens; return as a space-joined string for vectorizers."""
    return [" ".join(str(t) for t in d) for d in docs]


def count_matrix(docs, binary: bool = False, max_features: Optional[int] = None):
    """Count / binary-presence bag-of-tokens matrix."""
    vec = CountVectorizer(binary=binary, token_pattern=r"\S+",
                          max_features=max_features)
    return vec, vec.fit_transform(_tokenized(docs))


def tfidf_matrix(docs, max_features: Optional[int] = None):
    vec = TfidfVectorizer(token_pattern=r"\S+", max_features=max_features,
                          sublinear_tf=True)
    return vec, vec.fit_transform(_tokenized(docs))


def length_stats(docs) -> np.ndarray:
    """Row features: sequence length, unique-token count, mean token freq proxy.

    Returns an (n, 3) array; safe to concatenate with vectorized features.
    """
    out = np.zeros((len(docs), 3), dtype=np.float32)
    for i, d in enumerate(docs):
        out[i, 0] = len(d)
        out[i, 1] = len(set(d))
        out[i, 2] = np.nan_to_num(np.mean([1.0]) if d else 0.0)  # placeholder set below
        # mean token frequency in the row (frequency feature)
        counts = {}
        for t in d:
            counts[t] = counts.get(t, 0) + 1
        out[i, 2] = sum(counts.values()) / len(counts) if counts else 0.0
    return out


def build_pipeline(vectorizer: str = "tfidf", selector="chi2",
                   k: int = 500) -> Tuple[Pipeline, dict]:
    """Return a scikit Pipeline (vectorizer -> SelectKBest) and its vectorizer.

    ``selector``: "chi2" | "mi" | None.
    """
    if vectorizer == "tfidf":
        vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True)
    elif vectorizer == "count":
        vec = CountVectorizer(token_pattern=r"\S+")
    else:  # binary
        vec = CountVectorizer(binary=True)
    stages = [("vect", vec)]
    if selector == "chi2":
        stages.append(("select", SelectKBest(chi2, k=k)))
    elif selector == "mi":
        stages.append(("select", SelectKBest(mutual_info_classif, k=k)))
    pipe = Pipeline(stages)
    return pipe, {"vectorizer": vectorizer, "selector": selector, "k": k}