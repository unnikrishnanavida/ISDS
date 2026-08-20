"""Statistical validation (Phase 30).

Paired tests for matched (same-seed) ISDS vs ISDS-X comparisons:
    - paired t-test (parametric)
    - Wilcoxon signed-rank (non-parametric fallback)
    - bootstrap confidence interval for the mean difference
    - Cohen's d effect size

All functions are defensive about sample size and zero variance so no
experiment crashes.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

try:
    from scipy import stats as _stats
except Exception:  # pragma: no cover
    _stats = None


def _paired_values(a: Sequence[float], b: Sequence[float]):
    a = [float(x) for x in a]
    b = [float(x) for x in b]
    if len(a) != len(b):
        raise ValueError("Paired samples must have equal length")
    return a, b


def paired_ttest(a: Sequence[float], b: Sequence[float]) -> Dict[str, Optional[float]]:
    a, b = _paired_values(a, b)
    out: Dict[str, Optional[float]] = {"test": "paired_t", "n": len(a)}
    if _stats is None or len(a) < 2:
        return out
    try:
        t, p = _stats.ttest_rel(a, b)
        out["statistic"] = float(t)
        out["p_value"] = float(p)
    except Exception:
        pass
    return out


def wilcoxon_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, Optional[float]]:
    a, b = _paired_values(a, b)
    out: Dict[str, Optional[float]] = {"test": "wilcoxon", "n": len(a)}
    if _stats is None or len(a) < 2 or all(x == y for x, y in zip(a, b)):
        return out  # zero-difference data has no meaningful rank test
    try:
        stat, p = _stats.wilcoxon(a, b)
        out["statistic"] = float(stat)
        out["p_value"] = float(p)
    except Exception:
        pass
    return out


def bootstrap_ci(a: Sequence[float], b: Sequence[float], *,
                 n_boot: int = 2000, seed: int = 42,
                 alpha: float = 0.05) -> Dict[str, float]:
    """Bootstrap CI for mean(a - b)."""
    a, b = _paired_values(a, b)
    diffs = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    n = len(diffs)
    for i in range(n_boot):
        indices = rng.integers(0, n, size=n)
        means[i] = diffs[indices].mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "ci95": f"{diffs.mean():.4f} [{lo:.4f}, {hi:.4f}]",
        "bootstrap_n": n_boot,
    }


def cohens_d(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    a, b = _paired_values(a, b)
    da = np.asarray(a)
    db = np.asarray(b)
    diff = da - db
    mean_diff = float(diff.mean())
    std = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    d = mean_diff / std if std else 0.0
    return {"mean_diff": mean_diff, "cohens_d": d}


def full_paired_report(a: Sequence[float], b: Sequence[float],
                       label_a: str, label_b: str) -> Dict[str, Optional[float]]:
    """One-stop paired comparison report."""
    report: Dict[str, Optional[float]] = {
        "group_a": label_a, "group_b": label_b, "n": len(a),
    }
    report["mean_a"] = float(np.mean(a))
    report["mean_b"] = float(np.mean(b))
    report["mean_diff_a_minus_b"] = float(np.mean(a) - np.mean(b))
    report["ttest"] = paired_ttest(a, b)
    report["wilcoxon"] = wilcoxon_test(a, b)
    report["bootstrap_ci"] = bootstrap_ci(a, b)
    report["cohens_d"] = cohens_d(a, b)
    return report