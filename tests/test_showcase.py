"""Tests for the showcase hybrid pipeline (90%+ roadmap Phases 2, 4, 8, 10)."""
from __future__ import annotations

import sys
from collections import Counter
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
from isdsx.experiment import select_validation_threshold
from isdsx.stage1 import make_stage1_split
from isdsx.stage2 import ALIASES, stage2_development_indices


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


def test_validation_threshold_uses_candidate_and_returns_predictions():
    threshold, predictions, metrics = select_validation_threshold(
        ["1", "0", "1", "0"], [0.8, 0.7, 0.4, 0.2], "1", [0.5, 0.75])

    assert threshold == 0.75
    assert predictions == ["1", "0", "0", "0"]
    assert metrics["f1_macro"] == pytest.approx(0.7333333333)


def test_stage1_split_matches_final_holdout_and_is_disjoint(question_data):
    _, labels, _ = question_data
    split = make_stage1_split(labels, seed=42, test_size=0.15,
                              validation_fraction=0.15)
    groups = [set(split[name]) for name in ("train", "validation", "test")]

    assert [len(split[name]) for name in ("train", "validation", "test")] == [
        1250, 221, 260]
    assert not (groups[0] & groups[1] or groups[0] & groups[2]
                or groups[1] & groups[2])
    assert [dict(Counter(labels[index] for index in split[name]))
            for name in ("train", "validation", "test")] == [
        {"0": 647, "1": 603},
        {"0": 114, "1": 107},
        {"0": 135, "1": 125},
    ]


def test_stage2_development_pool_excludes_stage1_final_holdout(question_data):
    _, labels, _ = question_data
    stage1 = make_stage1_split(labels, seed=42, test_size=0.15,
                               validation_fraction=0.15)
    development = set(stage2_development_indices(labels, seed=42))

    assert development == set(stage1["train"] + stage1["validation"])
    assert development.isdisjoint(stage1["test"])
    assert ALIASES["D_ordinary_lcs"] == "B_no_local_search"
    assert ALIASES["I_hybrid_no_rule_features"] == "F_binary_tokens_no_rules"