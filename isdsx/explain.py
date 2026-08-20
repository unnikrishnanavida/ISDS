"""Explainability (Phase 22).

For every prediction, expose the rule-level evidence:
    input sequence -> scored rules -> winning rule -> prediction -> confidence.

Because the original ``predict_seq`` returns only (label, type), this module
re-scores each rule independently so the *why* of a decision can be inspected.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    from ISDS import utils
except Exception:  # candidate package may expose the same API
    from ISDS import utils


def explain_prediction(seq, rules, labels_set, top_n: int = 5) -> Dict[str, Any]:
    """Score every rule against a sequence and describe the decision.

    Returns:
        {
          "prediction": label,
          "match_type": "EXACT"|"PARTIAL",
          "input_length": len(seq),
          "scored_rules": [ {label, pattern, precision, score, matches} ... ],
          "winning_rule": {...} | None,
          "confidence": float  (winning rule precision, or 0.0)
        }
    """
    pred_label = labels_set[0] if labels_set else None
    max_score = 0.0
    match_type = "EXACT"
    scores: List[Dict[str, Any]] = []
    for rule in rules:
        score = utils.LCS(seq, rule.pattern, getattr(rule, "precision", 0.0), max_score)
        scores.append({
            "label": str(rule.label),
            "pattern": list(rule.pattern),
            "precision": float(getattr(rule, "precision", 0.0)),
            "score": float(score),
            "matches": _subseq_positions(seq, rule.pattern),
        })
        if score > max_score:
            max_score = score
            pred_label = rule.label
            match_type = "PARTIAL" if score < getattr(rule, "precision", 0.0) else "EXACT"

    winning = max(scores, key=lambda s: s["score"]) if scores else None
    confidence = float(winning["precision"]) if winning else 0.0
    scored = sorted(scores, key=lambda s: -s["score"])[:top_n]
    return {
        "prediction": pred_label,
        "match_type": match_type,
        "input_length": len(seq),
        "scored_rules": scored,
        "winning_rule": winning,
        "confidence": confidence,
    }


def _subseq_positions(seq, pattern):
    """Return earliest start indices of a subsequence match in seq."""
    indices = []
    i = 0
    for token in pattern:
        try:
            j = seq.index(token, i)
            indices.append(j)
            i = j + 1
        except ValueError:
            break
    return indices


def explain_dataset(X_test, rules, labels_set, sample: Optional[int] = 5) -> List[Dict[str, Any]]:
    """Explain the first ``sample`` test sequences."""
    return [explain_prediction(seq, rules, labels_set) for seq in X_test[:sample]]