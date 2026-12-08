"""Fair shared-split comparison of original ISDS and ISDS-X variants."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from isdsx.config import load_config
from isdsx.engine import git_dirty, git_head
from isdsx.metrics import binary_classification_metrics
from isdsx.reproducibility import set_seed

ROOT = Path(__file__).resolve().parents[1]


def make_stage1_split(labels, seed: int, test_size: float = 0.15,
                      validation_fraction: float = 0.15) -> dict[str, list[int]]:
    """Return shared stratified indices matching the final-holdout protocol."""
    labels = np.asarray(labels)
    indices = np.arange(len(labels))
    development_indices, test_indices = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=labels)
    train_indices, validation_indices = train_test_split(
        development_indices, test_size=validation_fraction,
        random_state=seed, stratify=labels[development_indices])
    return {
        "train": train_indices.tolist(),
        "validation": validation_indices.tolist(),
        "test": test_indices.tolist(),
    }


def _ordinary_matcher(candidate_utils):
    class OrdinaryLCS:
        def score(self, seq, pattern, precision=1.0, max_score=0.0):
            return candidate_utils.LCS(seq, pattern, precision, max_score)

    return OrdinaryLCS()


def _predict(sequences, rules, labels, predict_one):
    started = time.perf_counter()
    predictions = [predict_one(seq, rules, labels) for seq in sequences]
    return predictions, time.perf_counter() - started


def _record_method(name: str, predictions, truth, labels, rules,
                   training_seconds: float, inference_seconds: float,
                   **details) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix

    return {
        "name": name,
        "metrics": binary_classification_metrics(truth, predictions),
        "confusion_matrix": confusion_matrix(
            truth, predictions, labels=labels).tolist(),
        "predictions": list(predictions),
        "rule_count": len(rules),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        **details,
    }


def run_stage1_comparison(config_path: str | Path | None = None,
                          seed: int | None = None) -> dict[str, Any]:
    """Run five methods against one stratified test set and save a new record."""
    from isdsx.showcase import (MODEL_REGISTRY, rule_activation_features,
                                transform_token_features)
    from isdsx.tfidf_weights import TfidfWeights
    from isdsx.weighted_lcs import make_weighted_lcs

    config_path = Path(config_path or ROOT / "configs" / "final.yaml")
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    seed = int(config["experiment"]["seed"] if seed is None else seed)
    set_seed(seed)

    # Import by distinct package names; do not shadow or mutate sys.path.
    from ISDS import train as original_train
    from ISDS import utils as original_utils
    from ISDS_X.ISDS import train as candidate_train
    from ISDS_X.ISDS import utils as candidate_utils

    data_path = ROOT / config["data"]["filepath"]
    sequences, targets, itemset, _ = original_utils.datainput(str(data_path))
    labels = sorted(set(targets))
    split = make_stage1_split(
        targets, seed=seed,
        test_size=float(config["data"].get("test_size", 0.15)),
        validation_fraction=0.15)
    train_indices = split["train"]
    validation_indices = split["validation"]
    test_indices = split["test"]
    dev_indices = train_indices + validation_indices
    X_train = [sequences[index] for index in train_indices]
    y_train = [targets[index] for index in train_indices]
    X_validation = [sequences[index] for index in validation_indices]
    y_validation = [targets[index] for index in validation_indices]
    X_dev = [sequences[index] for index in dev_indices]
    y_dev = [targets[index] for index in dev_indices]
    X_test = [sequences[index] for index in test_indices]
    y_test = [targets[index] for index in test_indices]

    mining = config["mining"]
    optimization = config["optimization"]
    k = int(mining["k"])
    max_rule = int(mining["max_rule"])

    # Original ISDS always uses ProcessPoolExecutor internally and has no
    # workers/seed controls. Capture its own method result without altering it.
    set_seed(seed)
    started = time.perf_counter()
    original_rules = original_train.fit(X_dev, y_dev, k=k, max_rule=max_rule)
    original_training_seconds = time.perf_counter() - started
    original_predictions, original_inference_seconds = _predict(
        X_test, original_rules, labels,
        lambda seq, rules, labs: original_utils.predict_seq(seq, rules, labs)[0])
    original_record = _record_method(
        "Original ISDS", original_predictions, y_test, labels, original_rules,
        original_training_seconds, original_inference_seconds,
        training_implementation="original ProcessPoolExecutor fit()",
        configured_particles=int(optimization.get("particles", 20)),
        effective_particles="number of mined rules (original implementation)")

    # Fit the candidate core once; all three rule-classifier variants share
    # these same learned rules and the same test examples.
    started = time.perf_counter()
    candidate_rules = candidate_train.fit(
        X_dev, y_dev, k=k, max_rule=max_rule,
        particles=int(optimization.get("particles", 20)),
        max_iter=int(optimization.get("max_iter", 100)),
        c1=float(optimization.get("c1", 1)),
        c2=float(optimization.get("c2", 1)),
        c3=float(optimization.get("c3", 1)),
        c4=float(optimization.get("c4", 1)),
        seed=seed, workers=1)
    candidate_training_seconds = time.perf_counter() - started

    ordinary_predictions, ordinary_inference_seconds = _predict(
        X_test, candidate_rules, labels,
        lambda seq, rules, labs: candidate_utils.predict_seq(seq, rules, labs)[0])
    ordinary_record = _record_method(
        "ISDS-X, ordinary LCS", ordinary_predictions, y_test, labels,
        candidate_rules, candidate_training_seconds,
        ordinary_inference_seconds,
        prediction_policy="candidate predict_seq over all selected rules")

    weight_started = time.perf_counter()
    weights = TfidfWeights().fit(X_dev)
    weighted_matcher = make_weighted_lcs(
        weights.token_weights(), default_weight=weights.default_weight)
    weight_fit_seconds = time.perf_counter() - weight_started
    weighted_predictions, weighted_inference_seconds = _predict(
        X_test, candidate_rules, labels,
        lambda seq, rules, labs: candidate_utils.predict_seq(
            seq, rules, labs, matcher=weighted_matcher.score)[0])
    weighted_record = _record_method(
        "ISDS-X, weighted LCS", weighted_predictions, y_test, labels,
        candidate_rules, candidate_training_seconds + weight_fit_seconds,
        weighted_inference_seconds,
        prediction_policy="candidate predict_seq with train+validation IDF weights",
        weight_fit_samples=len(X_dev))

    from isdsx.decision_set import DecisionSet
    ordinary_matcher = _ordinary_matcher(candidate_utils)
    decision_set = DecisionSet(candidate_rules, labels, matcher=ordinary_matcher)
    started = time.perf_counter()
    decision_predictions = decision_set.predict(X_test)
    decision_inference_seconds = time.perf_counter() - started
    decision_record = _record_method(
        "Pure ISDS-X Decision Set", decision_predictions, y_test, labels,
        candidate_rules, candidate_training_seconds,
        decision_inference_seconds,
        prediction_policy="per-class maximum ordinary-LCS rule score")

    # The hybrid uses the same candidate rules but adds token and rule features.
    started = time.perf_counter()
    X_dev_tokens, X_test_tokens = transform_token_features(
        X_dev, y_dev, X_test, vectorizer="binary",
        selector_k=int(config.get("model", {}).get("selector_k", 800)))
    rule_train = rule_activation_features(
        X_dev, candidate_rules, labels, matcher=ordinary_matcher)
    rule_test = rule_activation_features(
        X_test, candidate_rules, labels, matcher=ordinary_matcher)
    X_dev_hybrid = np.hstack([X_dev_tokens, rule_train])
    X_test_hybrid = np.hstack([X_test_tokens, rule_test])
    feature_seconds = time.perf_counter() - started
    from sklearn.ensemble import RandomForestClassifier
    classifier = RandomForestClassifier(n_estimators=200, random_state=seed)
    started = time.perf_counter()
    classifier.fit(X_dev_hybrid, y_dev)
    hybrid_training_seconds = time.perf_counter() - started
    started = time.perf_counter()
    hybrid_predictions = classifier.predict(X_test_hybrid).tolist()
    hybrid_inference_seconds = time.perf_counter() - started
    hybrid_record = _record_method(
        "ISDS-X Hybrid Random Forest", hybrid_predictions, y_test, labels,
        candidate_rules,
        candidate_training_seconds + feature_seconds + hybrid_training_seconds,
        hybrid_inference_seconds,
        classifier="RandomForestClassifier",
        classifier_parameters={"n_estimators": 200, "random_state": seed},
        feature_fit_samples=len(X_dev),
        feature_count=int(X_dev_hybrid.shape[1]),
        rule_feature_count=int(rule_train.shape[1]))

    dataset_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result = {
        "experiment": "stage1_shared_split_comparison",
        "run_id": run_id,
        "source": {"git_commit": git_head(), "git_dirty": git_dirty()},
        "environment": {"python": platform.python_version(),
                        "numpy": np.__version__},
        "dataset": {"path": str(data_path.relative_to(ROOT)),
                    "sha256": dataset_hash,
                    "samples": len(sequences), "tokens": len(itemset)},
        "config": config,
        "split": {
            "seed": seed,
            "train_size": len(train_indices),
            "validation_size": len(validation_indices),
            "test_size": len(test_indices),
            "train_indices": train_indices,
            "validation_indices": validation_indices,
            "test_indices": test_indices,
            "train_label_counts": dict(__import__("collections").Counter(y_train)),
            "validation_label_counts": dict(__import__("collections").Counter(y_validation)),
            "test_label_counts": dict(__import__("collections").Counter(y_test)),
        },
        "methodology": {
            "training_rows": len(dev_indices),
            "mining": {"k": k, "max_rule": max_rule},
            "candidate_optimizer": {
                "max_iter": int(optimization.get("max_iter", 100)),
                "seed": seed, "workers": 1,
                "configured_particles": int(optimization.get("particles", 20)),
                "effective_particles": "number of mined rules; fit() ignores particles parameter",
            },
            "hybrid_threshold": 0.5,
            "test_set_used_for_tuning": False,
            "shared_candidate_rules": True,
        },
        "methods": [original_record, ordinary_record, weighted_record,
                    decision_record, hybrid_record],
        "ground_truth": y_test,
    }
    output_dir = ROOT / "results" / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"stage1_{run_id}.json"
    result["output_path"] = str(output_path.relative_to(ROOT))
    output_path.write_text(json.dumps(result, indent=2, default=str),
                           encoding="utf-8")
    return result


def run_stage1_cli(args) -> int:
    result = run_stage1_comparison(args.config, args.seed)
    print(f"Stage 1 comparison saved to {result['output_path']}")
    for method in result["methods"]:
        metrics = method["metrics"]
        print(f"{method['name']}: accuracy={metrics['accuracy']:.4f}, "
              f"macro_f1={metrics['f1_macro']:.4f}, "
              f"rules={method['rule_count']}")
    return 0