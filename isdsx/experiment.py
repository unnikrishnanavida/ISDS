"""Final ISDS-X experiment command (Showcase Phase 20).

    python -m isdsx experiment --config configs/final.yaml

Writes to results/final/:
  final_metrics.json  confusion_matrix.png  model_comparison.json
  feature_importance.json  rule_statistics.json  experiment.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from isdsx.config import load_config
from isdsx.engine import load_encoded, git_head
from isdsx.showcase import (MODEL_REGISTRY, rule_activation_features,
                            mine_label_rules, transform_token_features)
from isdsx.metrics import binary_classification_metrics, rule_statistics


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
    import time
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

    # Threshold tuned on validation only (Phase 8).
    X_tr, X_va, _ = _build(X_train, y_train, X_val, label_set)
    clf = MODEL_REGISTRY["random_forest"]()
    clf.fit(X_tr, y_train)
    val_proba = clf.predict_proba(X_va)[:, 1]
    best_t, best_f1 = 0.5, -1.0
    for t in [0.40, 0.45, 0.50, 0.55, 0.60]:
        p = [pos_label if v >= best_t else label_set[0] for v in val_proba]
        m = binary_classification_metrics(y_val, p)
        if (m["f1_macro"] or 0.0) > best_f1:
            best_t, best_f1 = t, m["f1_macro"]

    # Final untouched test with Weighted-LCS matcher (abstract alignment):
    # TF-IDF weights fit on DEV (train+val) only, never on the test set.
    use_weighted = bool(config.get("model", {}).get("use_weighted_lcs", False))
    matcher = None
    from isdsx.tfidf_weights import TfidfWeights
    from isdsx.weighted_lcs import make_weighted_lcs
    if use_weighted:
        tw = TfidfWeights()
        tw.fit(list(X_train) + list(X_val))
        matcher = make_weighted_lcs(tw.token_weights(),
                                    default_weight=tw.default_weight)

    X_dev, X_fin, rules_fin = _build(X_train + X_val, y_train + y_val,
                                     X_test, label_set, matcher=matcher)
    clf_final = MODEL_REGISTRY["random_forest"]()
    clf_final.fit(X_dev, y_train + y_val)
    fin_pred = clf_final.predict(X_fin)
    final_metrics = binary_classification_metrics(y_test, fin_pred)
    final_metrics["threshold"] = best_t
    final_metrics["weighted_lcs"] = bool(use_weighted)

    out_dir = ROOT / "results" / "final"
    out_dir.mkdir(parents=True, exist_ok=True)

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
    from isdsx.showcase import run_model_cv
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
    if use_weighted and matcher is not None:
        (out_dir / "tfidf_weights.json").write_text(
            json.dumps({"token_weights": tw.token_weights(),
                        "default_weight": tw.default_weight,
                        "top_tokens": tw.top_tokens(15)},
                       indent=2, default=str), encoding="utf-8")

        # Explain one prediction with weighted evidence (Phase 17).
        from isdsx.decision_set import DecisionSet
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
    from isdsx.engine import timestamp
    (out_dir / "experiment.json").write_text(
        json.dumps({
            "experiment": config["experiment"]["name"],
            "git_commit": git_head(), "seed": seed,
            "timestamp": timestamp(),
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