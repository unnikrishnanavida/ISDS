"""Tests for the showcase hybrid pipeline (90%+ roadmap Phases 2, 4, 8, 10)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pytest

from isdsx.showcase import (MODEL_REGISTRY, transform_token_features,
                            mine_label_rules, rule_activation_features,
                            run_model_cv)
from isdsx.audit import audit_dataset
from isdsx.config import load_config


@pytest.fixture(scope="module")
def question_data():
    config = load_config(ROOT / "configs" / "baseline.yaml")
    from isdsx.engine import load_encoded
    return load_encoded(ROOT / config["data"]["filepath"])


def test_transform_token_features_shared_alphabet():
    docs = [[1, 2, 3], [2, 3], [4]]
    labels = ["0", "0", "1"]
    X_tr, X_te = transform_token_features(docs, labels, docs,
                                          vectorizer="binary", selector_k=2)
    assert X_tr.shape[1] == X_te.shape[1]
    assert X_tr.shape[0] == len(docs)
    assert X_te.shape[0] == len(docs)


def test_mine_label_rules_produces_rules(question_data):
    db, labels, _ = question_data
    small = [(seq, lab) for seq, lab in zip(db[:200], labels[:200])]
    docs = [s for s, _ in small]
    labs = [l for _, l in small]
    rules = mine_label_rules(docs, labs, sorted(set(labs)),
                             k=50, max_rule=10, candidate=True)
    assert isinstance(rules, list)
    assert all(hasattr(r, "pattern") for r in rules)


def test_rule_activation_features_shape(question_data):
    db, labels, _ = question_data
    label_set = sorted(set(labels))
    rules = mine_label_rules(db[:150], labels[:150], label_set,
                             k=50, max_rule=10, candidate=True)
    feats = rule_activation_features(db[:5], rules, label_set)
    assert feats.shape == (5, 2 * len(label_set))


def test_audit_reports_class_distribution(question_data):
    from pathlib import Path
    db, labels, _ = question_data
    # Use the actual file for a full audit; the config points at it.
    config = load_config(ROOT / "configs" / "baseline.yaml")
    report = audit_dataset(ROOT / config["data"]["filepath"])
    assert report["n_samples"] == 1731
    assert report["n_classes"] == 2
    assert report["class_imbalance_ratio"] is not None


def test_model_registry_has_core_models():
    for name in ["logistic", "random_forest", "hist_gradient", "extra_trees"]:
        assert name in MODEL_REGISTRY