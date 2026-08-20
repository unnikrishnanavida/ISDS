"""Unit tests for TF-IDF weighted LCS (Abstract alignment Phase 11).

Covers the 10 required scenarios: identical->max, disjoint->min, informative
tokens outweigh common ones, weight sensitivity, ordering, empty handling,
unknown tokens, determinism, no NaN, normalized range.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from isdsx.weighted_lcs import WeightedLCS, make_weighted_lcs
from isdsx.tfidf_weights import TfidfWeights


def _matcher(**weights):
    return make_weighted_lcs(weights, default_weight=0.1)


def test_identical_sequences_maximum():
    w = _matcher(a=0.9, b=0.8)
    assert w.score(["a", "b"], ["a", "b"]) == pytest.approx(1.0)
    assert w.score(["x", "y", "z"], ["x", "y", "z"]) == pytest.approx(1.0)


def test_disjoint_sequences_minimum():
    w = _matcher(a=0.9, b=0.8)
    assert w.score(["p", "q"], ["a", "b"]) == 0.0
    assert w.score([], ["a"]) == 0.0


def test_high_tfidf_token_contributes_more():
    # Partial match: seq=[a] vs pattern=[a,b]. Normalized score =
    # w(a)/(w(a)+w(b)). A high-information 'a' scores higher than a low one.
    hi = _matcher(a=0.9, b=0.1)
    lo = _matcher(a=0.1, b=0.9)
    assert hi.score(["a"], ["a", "b"]) > lo.score(["a"], ["a", "b"])
    assert hi.score(["a"], ["a", "b"]) > 0.5
    assert lo.score(["a"], ["a", "b"]) < 0.5


def test_changing_token_weight_changes_score():
    seq = ["a"]
    pat = ["a", "b"]
    low = _matcher(a=0.1, b=0.1).score(seq, pat)   # 0.1 / 0.2 = 0.5
    high = _matcher(a=0.9, b=0.1).score(seq, pat)  # 0.9 / 1.0 = 0.9
    assert high > low


def test_order_is_respected():
    w = _matcher(a=0.9, b=0.8)
    forward = w.score(["a", "x", "b"], ["a", "b"])
    backward = w.score(["a", "x", "b"], ["b", "a"])
    assert forward > backward
    assert forward == pytest.approx(1.0)
    assert 0.0 < backward < 1.0


def test_empty_sequences_handled():
    w = _matcher(a=0.9)
    assert w.score([], ["a"]) == 0.0
    assert w.score(["a"], []) == 0.0
    assert w.score([], []) == 0.0
    detail = w.detail([], ["a"])
    assert detail["matched_weight"] == 0.0


def test_unknown_token_gets_defined_weight():
    w = _matcher(a=0.9)
    assert w.weight_of("zzz_unknown") == pytest.approx(0.1)
    # An unknown-only perfect match still normalizes to 1.0 (defined weight).
    assert w.score(["zzz_unknown"], ["zzz_unknown"]) == pytest.approx(1.0)


def test_deterministic():
    w = _matcher(a=0.9, b=0.8)
    seq, pat = ["a", "b", "c"], ["a", "c"]
    assert w.score(seq, pat) == w.score(seq, pat)
    assert w.detail(seq, pat) == w.detail(seq, pat)


def test_no_nan_inf():
    w = _matcher(a=float("inf"))  # guard against pathological weights
    w._weights["zzz"] = float("nan")
    for seq, pat in [(["a"], ["a"]), ([], ["b"]), (["nope"], ["zzz"])]:
        v = w.score(seq, pat)
        assert math.isfinite(v)
        d = w.detail(seq, pat)
        assert math.isfinite(d["normalized_score"])


def test_normalized_range():
    w = _matcher(a=0.9, b=0.8, c=0.2)
    vals = [w.score(seq, pat)
            for seq in (["a"], ["a", "b"], ["a", "x", "b"], ["c"], [])
            for pat in (["a"], ["a", "b"], ["b", "a"], ["c"])]
    for v in vals:
        assert 0.0 <= v <= 1.0


def test_tfidf_weights_are_train_fit_and_finite():
    t = TfidfWeights()
    t.fit([[1, 2, 3]] * 4 + [[4, 5, 6], [4, 5, 6]])
    weights = t.token_weights()
    assert len(weights) > 0
    assert all(math.isfinite(v) for v in weights.values())
    assert t.fitted()
    assert t.get("999999") == pytest.approx(t.default_weight)