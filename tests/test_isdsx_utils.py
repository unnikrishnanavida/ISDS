"""Tests for ISDS-X infrastructure: feature selection, metrics, statistics,
explainability, and the multi-objective objective (Phases 7, 8, 22, 30)."""
from __future__ import annotations

import sys
from pathlib import Path

ISDSX = Path(__file__).resolve().parents[1] / "ISDS_X"
if str(ISDSX) not in sys.path:
    sys.path.insert(0, str(ISDSX))

import pytest

from isdsx.featureselection import token_mutual_information, select_tokens, filter_sequences
from isdsx.metrics import binary_classification_metrics, rule_statistics, summarize
from isdsx.explain import explain_prediction, explain_dataset
from isdsx.statistics import full_paired_report, bootstrap_ci
from ISDS.rule import Rule


# ---------------------------------------------------------------------------
# Feature selection (Phase 8)
# ---------------------------------------------------------------------------
def test_token_mutual_information_is_nonnegative_for_separating_tokens():
    seqs = [["A", "X"], ["A", "X"], ["B", "Y"], ["B", "Y"]]
    labels = ["p", "p", "n", "n"]
    mi = token_mutual_information(seqs, labels)
    assert all(v >= 0.0 for v in mi.values())
    # 'A' presence perfectly splits labels p/n (given our toy data), so its MI
    # should be at least as high as a random token's.
    assert mi["A"] >= mi.get("Z", 0.0)


def test_select_tokens_top_k_and_filter():
    seqs = [["A", "B"], ["A", "C"], ["D", "E"]]
    labels = ["p", "p", "n"]
    kept, _ = select_tokens(seqs, labels, top_k=2)
    filtered = filter_sequences(seqs, kept)
    assert all(all(t in kept for t in seq) for seq in filtered)


# ---------------------------------------------------------------------------
# Metrics (Phase 3.3, 21)
# ---------------------------------------------------------------------------
def test_rule_statistics_empty():
    s = rule_statistics([])
    assert s["rule_count"] == 0 and s["average_rule_length"] == 0.0


def test_rule_statistics_counts_duplicates():
    rules = [
        Rule([1], {0}, set(), 2, 2, "A"),
        Rule([1], {1}, set(), 2, 2, "A"),  # same (label, pattern) -> duplicate
        Rule([2], {0}, set(), 2, 2, "B"),
    ]
    s = rule_statistics(rules)
    assert s["duplicate_patterns"] == 1


def test_summarize_mean_std():
    records = [{"accuracy": 0.8}, {"accuracy": 0.9}, {"accuracy": 0.7}]
    summ = summarize(records, "accuracy")
    assert abs(summ["mean"] - 0.8) < 1e-9
    assert summ["n"] == 3


# ---------------------------------------------------------------------------
# Explainability (Phase 22)
# ---------------------------------------------------------------------------
def _rules_for_explain():
    return [
        Rule([1, 2], {0}, set(), 2, 2, "A"),
        Rule([3, 4], {1}, {0}, 2, 2, "B"),
    ]


def test_explain_prediction_structure():
    rules = _rules_for_explain()
    info = explain_prediction([1, 2, 9], rules, ["A", "B"])
    assert info["prediction"] in ("A", "B")
    assert "scored_rules" in info and "winning_rule" in info
    assert isinstance(info["confidence"], (int, float))


def test_explain_dataset_returns_requested_slice():
    rules = _rules_for_explain()
    samples = explain_dataset([[1, 2], [3, 4], [5]], rules, ["A", "B"], sample=2)
    assert len(samples) == 2


# ---------------------------------------------------------------------------
# Statistics (Phase 30)
# ---------------------------------------------------------------------------
def test_bootstrap_ci_produces_interval():
    a = [0.9, 0.88, 0.87, 0.91]
    b = [0.85, 0.82, 0.81, 0.83]
    ci = bootstrap_ci(a, b, n_boot=200, seed=1)
    assert ci["ci_low"] < ci["ci_high"]
    assert ci["mean_diff"] > 0  # a is bigger


def test_full_paired_test_reports_difference():
    from isdsx.statistics import full_paired_report
    a = [0.9, 0.88, 0.87, 0.91, 0.9]
    b = [0.85, 0.82, 0.81, 0.83, 0.84]
    rep = full_paired_report(a, b, "orig", "cand")
    assert rep["mean_a"] > rep["mean_b"]
    assert "ttest" in rep and "wilcoxon" in rep