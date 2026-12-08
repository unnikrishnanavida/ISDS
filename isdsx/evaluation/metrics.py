"""Comprehensive classification and rule-quality metrics (Phase 3.3 / 21).

Used by the experiment engine and CLI. All functions are defensive against
degenerate inputs (empty predictions, single-class folds) so no experiment
crashes or produces NaN.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

try:
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        f1_score,
    )
except ImportError:  # pragma: no cover
    accuracy_score = balanced_accuracy_score = matthews_corrcoef = None
    precision_score = recall_score = f1_score = None

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
except ImportError:  # pragma: no cover
    roc_auc_score = average_precision_score = None


def _safe(fn, *args, **kwargs):
    try:
        val = fn(*args, **kwargs)
        return float(val) if val is not None and not np.isnan(val) else None
    except Exception:
        return None


def binary_classification_metrics(y_true: Sequence, y_pred: Sequence) -> Dict[str, Any]:
    """Metrics for a classification result. Returns None placeholders for
    degenerate cases instead of raising / returning NaN."""
    y_true = list(y_true)
    y_pred = list(y_pred)
    n = len(y_true)
    out: Dict[str, Any] = {
        "samples": n,
        "accuracy": None,
        "balanced_accuracy": None,
        "precision_macro": None,
        "recall_macro": None,
        "f1_macro": None,
        "precision_weighted": None,
        "f1_weighted": None,
        "f1_binary_pos": None,
        "mcc": None,
        "specificity_macro": None,
    }
    if n == 0 or len(y_pred) != n:
        return out

    acc = _safe(accuracy_score, y_true, y_pred)
    bal_acc = _safe(balanced_accuracy_score, y_true, y_pred)
    prec = _safe(precision_score, y_true, y_pred, average="macro", zero_division=0)
    rec = _safe(recall_score, y_true, y_pred, average="macro", zero_division=0)
    f1 = _safe(f1_score, y_true, y_pred, average="macro", zero_division=0)
    prec_w = _safe(precision_score, y_true, y_pred, average="weighted", zero_division=0)
    f1_w = _safe(f1_score, y_true, y_pred, average="weighted", zero_division=0)
    mcc = _safe(matthews_corrcoef, y_true, y_pred)

    # Specificity (per-class true-negative ratio), macro-averaged.
    specificity = _specificity_macro(y_true, y_pred)

    out.update(
        accuracy=acc, balanced_accuracy=bal_acc,
        precision_macro=prec, recall_macro=rec, f1_macro=f1,
        precision_weighted=prec_w, f1_weighted=f1_w,
        specificity_macro=specificity, mcc=mcc,
    )
    return out


def _specificity_macro(y_true, y_pred):
    classes = sorted(set(y_true) | set(y_pred))
    if not classes:
        return None
    ratios = []
    for c in classes:
        tn = sum(1 for a, b in zip(y_true, y_pred) if a != c and b != c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        ratios.append(tn / (tn + fp) if (tn + fp) else 0.0)
    return float(np.mean(ratios)) if ratios else None


def binarize_scores(y_true, scores: Sequence[float], pos_label=None) -> Dict[str, Any]:
    """ROC-AUC / PR-AUC from raw positive-class scores, when provided."""
    out: Dict[str, Any] = {"roc_auc": None, "pr_auc": None}
    if roc_auc_score is None or scores is None:
        return out
    y_true = list(y_true)
    classes = sorted(set(y_true))
    if len(classes) != 2:
        return out
    if pos_label is None:
        pos_label = classes[1]  # use the later class as positive by default
    binary = [1 if y == pos_label else 0 for y in y_true]
    scores = list(scores)
    if len(scores) != len(binary) or len(set(scores)) < 2:
        return out
    try:
        out["roc_auc"] = _safe(roc_auc_score, binary, scores)
        out["pr_auc"] = _safe(average_precision_score, binary, scores)
        out["pos_label"] = pos_label
    except Exception:
        pass
    return out


def rule_statistics(rules) -> Dict[str, Any]:
    """Aggregate rule-set statistics (Phase 21). Returns zeros for empty."""
    lengths = [len(r.pattern) for r in rules]
    counts: Dict[str, Any] = {
        "rule_count": len(rules),
        "average_rule_length": float(np.mean(lengths)) if lengths else 0.0,
        "max_rule_length": int(max(lengths)) if lengths else 0,
        "min_rule_length": int(min(lengths)) if lengths else 0,
        "std_rule_length": float(np.std(lengths)) if lengths else 0.0,
        "average_precision": 0.0,
        "average_recall": 0.0,
        "duplicate_patterns": 0,
    }
    if not rules:
        return counts
    precs = [getattr(r, "precision", 0.0) for r in rules]
    recs = [getattr(r, "recall", 0.0) for r in rules]
    counts["average_precision"] = float(np.mean(precs))
    counts["average_recall"] = float(np.mean(recs))
    seen = set()
    dup = 0
    for r in rules:
        key = (str(r.label), tuple(r.pattern))
        if key in seen:
            dup += 1
        seen.add(key)
    counts["duplicate_patterns"] = dup
    return counts


def summarize(records: Sequence[Dict[str, Any]], field: str) -> Dict[str, Any]:
    """Mean / std / min / max / CI-95 for a numeric metric across runs (Phase 12)."""
    values = [float(r[field]) for r in records if isinstance(r.get(field), (int, float))]
    n = len(values)
    if not n:
        return {"field": field, "n": 0}
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    if n > 1:
        se = std / math.sqrt(n)
        ci = 1.96 * se
    else:
        ci = 0.0
    return {
        "field": field,
        "n": n,
        "mean": mean,
        "std": std,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "ci95": ci,
        "mean_ci": f"{mean:.4f} +/- {ci:.4f}",
    }