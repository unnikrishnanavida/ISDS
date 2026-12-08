"""Final ISDS-X experiment command (Showcase Phase 20).

    python -m isdsx experiment --config configs/final.yaml

Writes a unique run directory under results/final/runs/ so prior results are
preserved. Each run includes prediction-level test evidence and metadata.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

from isdsx.core.configuration import load_config
from isdsx.experiments.engine import load_encoded, git_head, git_dirty, timestamp
from isdsx.models.showcase import (MODEL_REGISTRY, rule_activation_features,
                                  mine_label_rules, transform_token_features)
from isdsx.evaluation.metrics import binary_classification_metrics, rule_statistics


def select_validation_threshold(y_true, positive_probabilities, pos_label,
                                candidates):
    """Select a binary decision threshold by validation macro F1."""
    labels = sorted(set(y_true))
    if len(labels) != 2 or pos_label not in labels:
        raise ValueError("threshold selection requires two labels and a valid positive label")
    if not candidates:
        raise ValueError("at least one threshold candidate is required")
    negative_label = next(label for label in labels if label != pos_label)

    best_threshold = None
    best_predictions = None
    best_metrics = None
    best_f1 = float("-inf")
    for threshold in candidates:
        predictions = [pos_label if probability >= threshold else negative_label
                       for probability in positive_probabilities]
        metrics = binary_classification_metrics(y_true, predictions)
        f1 = metrics["f1_macro"]
        if f1 is not None and f1 > best_f1:
            best_threshold = float(threshold)
            best_predictions = predictions
            best_metrics = metrics
            best_f1 = f1
    if best_threshold is None:
        raise ValueError("no candidate produced a valid validation score")
    return best_threshold, best_predictions, best_metrics


def _build(tr_docs, tr_lab, te_docs, label_set, k=500, selector_k=800,
           matcher=None):
    Xt, Xe = transform_token_features(tr_docs, tr_lab, te_docs,
                                      vectorizer="binary", selector_k=selector_k)
    rules = mine_label_rules(tr_docs, tr_lab, label_set, k=k, max_rule=20,
                             candidate=True)
    rt = rule_activation_features(tr_docs, rules, label_set, matcher=matcher)
    re_ = rule_activation_features(te_docs, rules, label_set, matcher=matcher)
    return np.hstack([Xt, rt]), np.hstack([Xe, re_]), rules


def run_experiment(config_path):
    """Full final experiment: pipeline fit -> threshold -> holdout test."""
    from sklearn.model_selection import train_test_split
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = load_config(config_path)
    seed = int(config["experiment"]["seed"])
    data_path = ROOT / config["data"]["filepath"]
    db, labels, _ = load_encoded(data_path)
    label_set = sorted(set(labels))

    X_pool, X_test, y_pool, y_test = train_test_split(
        db, labels, test_size=0.15, random_state=seed, stratify=labels)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.15, random_state=seed, stratify=y_pool)
    pos_label = label_set[1]
    use_weighted = bool(config.get("model", {}).get("use_weighted_lcs", False))
    matcher_val = None
    if use_weighted:
        from isdsx.matching.tfidf_weights import TfidfWeights
        from isdsx.matching.weighted_lcs import make_weighted_lcs
        tw_val = TfidfWeights().fit(X_train)
        matcher_val = make_weighted_lcs(
            tw_val.token_weights(), default_weight=tw_val.default_weight)

    # Threshold tuned on validation only (Phase 8).
    X_tr, X_va, _ = _build(X_train, y_train, X_val, label_set,
                            matcher=matcher_val)
    clf = MODEL_REGISTRY["random_forest"]()
    clf.fit(X_tr, y_train)
    positive_index = list(clf.classes_).index(pos_label)
    val_proba = clf.predict_proba(X_va)[:, positive_index]
    candidates = config.get("threshold_tune", {}).get(
        "values", [0.40, 0.45, 0.50, 0.55, 0.60])
    best_t, _, _ = select_validation_threshold(
        y_val, val_proba, pos_label, candidates)

    # Final untouched test with Weighted-LCS matcher (abstract alignment):
    # TF-IDF weights fit on DEV (train+val) only, never on the test set.
    matcher = None
    tw_final = None
    if use_weighted:
        tw_final = TfidfWeights().fit(list(X_train) + list(X_val))
        matcher = make_weighted_lcs(
            tw_final.token_weights(), default_weight=tw_final.default_weight)

    X_dev, X_fin, rules_fin = _build(X_train + X_val, y_train + y_val,
                                     X_test, label_set, matcher=matcher)
    clf_final = MODEL_REGISTRY["random_forest"]()
    clf_final.fit(X_dev, y_train + y_val)
    positive_index = list(clf_final.classes_).index(pos_label)
    fin_proba = clf_final.predict_proba(X_fin)[:, positive_index]
    negative_label = next(label for label in label_set if label != pos_label)
    fin_pred = [pos_label if probability >= best_t else negative_label
                for probability in fin_proba]
    final_metrics = binary_classification_metrics(y_test, fin_pred)
    final_metrics["threshold"] = best_t
    final_metrics["weighted_lcs"] = bool(use_weighted)
    final_metrics["correct"] = sum(
        truth == prediction for truth, prediction in zip(y_test, fin_pred))
    final_metrics["incorrect"] = len(y_test) - final_metrics["correct"]

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_root = ROOT / config.get("output", {}).get(
        "results_dir", "results/final")
    out_dir = output_root / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    from sklearn.metrics import classification_report, confusion_matrix
    test_record = {
        "experiment": config["experiment"]["name"],
        "seed": seed,
        "threshold": best_t,
        "labels": list(y_test),
        "predictions": list(fin_pred),
        "confusion_matrix": confusion_matrix(
            y_test, fin_pred, labels=label_set).tolist(),
        "classification_report": classification_report(
            y_test, fin_pred, labels=label_set, output_dict=True,
            zero_division=0),
    }
    (out_dir / "test_predictions.json").write_text(
        json.dumps(test_record, indent=2, default=str), encoding="utf-8")

    (out_dir / "final_metrics.json").write_text(
        json.dumps({"experiment": config["experiment"]["name"],
                    "architecture": "hybrid_rf_rule_features",
                    "seed": seed, "git_commit": git_head(),
                    "metrics": final_metrics}, indent=2, default=str),
        encoding="utf-8")

    # Confusion matrix.
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
    disp = ConfusionMatrixDisplay(confusion_matrix(
        y_test, fin_pred, labels=label_set), display_labels=label_set)
    disp.plot()
    plt.title("Hybrid ISDS-X + RF confusion matrix")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=120)
    plt.close()

    # Model comparison (CV).
    from isdsx.models.showcase import run_model_cv
    cv = run_model_cv(db, labels, models=["decision_tree", "logistic",
                                          "random_forest", "hist_gradient",
                                          "gradient", "extra_trees"],
                      vectorizer="binary", selector_k=800, n_folds=5, seed=seed)
    comparison = {}
    for m, folds in cv["models"].items():
        accs = [f["accuracy"] for f in folds]
        f1s = [f["f1_macro"] for f in folds]
        comparison[m] = {"accuracy_mean": float(np.mean(accs)),
                          "accuracy_std": float(np.std(accs)),
                          "f1_mean": float(np.mean(f1s)),
                          "f1_std": float(np.std(f1s))}
    (out_dir / "model_comparison.json").write_text(
        json.dumps(comparison, indent=2, default=str), encoding="utf-8")

    # Feature importance (token + length + rule features).
    importance = clf_final.feature_importances_
    n_rule_feats = 2 * len(label_set)
    n_length = 3
    n_token = X_fin.shape[1] - n_rule_feats - n_length
    names = [f"token_{i}" for i in range(n_token)] \
        + [f"len_{i}" for i in range(n_length)] \
        + [f"rule_best_{lab}" for lab in label_set] \
        + [f"rule_fire_{lab}" for lab in label_set]
    fi = sorted(zip(names, importance), key=lambda t: -t[1])[:40]
    (out_dir / "feature_importance.json").write_text(
        json.dumps({"top_features": [[n, float(v)] for n, v in fi]},
                   indent=2, default=str), encoding="utf-8")

    # Rule statistics.
    (out_dir / "rule_statistics.json").write_text(
        json.dumps(rule_statistics(rules_fin), indent=2, default=str),
        encoding="utf-8")

    # TF-IDF weights (only when the weighted path is on).
    if use_weighted and matcher is not None and tw_final is not None:
        (out_dir / "tfidf_weights.json").write_text(
            json.dumps({"token_weights": tw_final.token_weights(),
                        "default_weight": tw_final.default_weight,
                        "top_tokens": tw_final.top_tokens(15)},
                       indent=2, default=str), encoding="utf-8")

        # Explain one prediction with weighted evidence (Phase 17).
        from isdsx.models.decision_set import DecisionSet
        ds = DecisionSet(rules_fin, label_set, matcher=matcher)
        first = X_test[0]
        expl = ds.explain(first, top_n=4)
        expl["input_tokens"] = list(first)
        (out_dir / "explain_example.json").write_text(
            json.dumps(expl, indent=2, default=str), encoding="utf-8")

    # Ablation summary (Phase 13): point to the weighted-LCS comparison record.
    wlcs_record = ROOT / "results" / "weighted_lcs" / "weighted_lcs_results.json"
    if wlcs_record.exists():
        import shutil
        shutil.copy2(wlcs_record, out_dir / "ablation_compare.json")

    # Experiment metadata.
    import hashlib
    (out_dir / "experiment.json").write_text(
        json.dumps({
            "experiment": config["experiment"]["name"],
            "git_commit": git_head(), "git_dirty": git_dirty(),
            "config": config, "seed": seed,
            "timestamp": timestamp(),
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
            "dataset_sha256": hashlib.sha256(
                Path(data_path).read_bytes()).hexdigest(),
            "architecture": "hybrid_rf_rule_features",
            "splits": {"train": len(X_train), "val": len(X_val),
                       "test": len(X_test)},
            "threshold": best_t}, indent=2, default=str),
        encoding="utf-8")

    print("== Final ISDS-X experiment ==", flush=True)
    for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "mcc"]:
        print(f"  {k} = {round(final_metrics[k], 4)}", flush=True)
    print(f"  n_rules = {len(rules_fin)}", flush=True)
    print(f"  outputs -> {out_dir}", flush=True)
    return final_metrics


def run_final_cli(args) -> int:
    path = getattr(args, "config", None) or str(ROOT / "configs" / "final.yaml")
    run_experiment(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(run_final_cli(type("A", (), {"config": "configs/final.yaml"})))