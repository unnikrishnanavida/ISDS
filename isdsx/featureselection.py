"""Feature selection for sequence data (Phase 8).

Tabular feature selection does not apply directly to subsequence mining, so the
analogue used here is **token-level filtering**: rank tokens (items) by their
mutual information with the class label over token presence, then retain the
top-k (or all tokens above a threshold). Low-information tokens are removed from
the sequences before mining.

This is an exploratory tool. The experiment runner compares full-alphabet vs
filtered-alphabet pipelines with identical evaluation and reports whether the
selection actually helps (it may not).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple


def _entropy(counts: Counter, total: int) -> float:
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        p = c / total
        if p > 0:
            h -= p * math.log2(p)
    return h


def token_mutual_information(seqs: Sequence[Sequence], labels: Sequence) -> Dict[str, float]:
    """MI(token; label) computed from token *presence* per sequence."""
    label_counts = Counter(labels)
    n = len(seqs)
    if n == 0:
        return {}
    h_y = _entropy(label_counts, n)

    token_seen = {t for seq in seqs for t in seq}
    mi: Dict[str, float] = {}
    for token in token_seen:
        present_y = Counter()
        absent_y = Counter()
        for seq, label in zip(seqs, labels):
            if token in seq:
                present_y[label] += 1
            else:
                absent_y[label] += 1
        present_n = sum(present_y.values())
        absent_n = sum(absent_y.values())
        # H(Y | token present)
        cond = 0.0
        for counts, size in ((present_y, present_n), (absent_y, absent_n)):
            if size == 0:
                continue
            w = size / n
            cond += w * _entropy(counts, size)
        mi[token] = h_y - cond
    return mi


def select_tokens(seqs: Sequence[Sequence], labels: Sequence,
                  top_k: Optional[int] = None,
                  min_mi: float = 0.0) -> Tuple[set, Dict[str, float]]:
    """Return (kept_token_set, mi_scores)."""
    mi = token_mutual_information(seqs, labels)
    ranked = sorted(mi.items(), key=lambda kv: (-kv[1], kv[0]))
    if top_k is not None and top_k < len(ranked):
        ranked = ranked[:top_k]
    kept = {t for t, score in ranked if score >= min_mi}
    return kept, dict(ranked)


def filter_sequences(seqs: Sequence[Sequence], kept: set) -> List[list]:
    """Drop filtered-out tokens from every sequence (order preserved)."""
    return [[t for t in seq if t in kept] for seq in seqs]