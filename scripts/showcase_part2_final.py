"""Showcase experiment part 2: threshold tuning + final untouched holdout.

Uses the hybrid ISDS-X + RandomForest architecture (Phase 4 goal). Threshold is
selected ONLY on the validation split (Phase 8), then LOCKED, and the final
metrics are reported on the never-before-seen test split (Phase 10).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isdsx.config import load_config
from isdsx.engine import load_encoded
from isdsx.showcase import (MODEL_REGISTRY, rule_activation_features,
                            mine_label_rules, transform_token_features)
from isdsx.metrics import binary_classification_metrics


def main() -> None:
    import json
    from sklearn.model_selection import train_test_split

    config = load_config(ROOT / "configs" / "baseline.yaml")
    seed = 42
    data_path = ROOT / config["data"]["filepath"]
    db, labels, _ = load_encoded(data_path)
    label_set = sorted(set(labels))

    # Fixed nested split: test is a true holdout; val used for threshold only.
    X_pool, X_test, y_pool, y_test = train_test_split(
        db, labels, test_size=0.15, random_state=seed, stratify=labels)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.15, random_state=seed, stratify=y_pool)
    print(f"train={len(X_train)} val={len(X_val)} test={len(X_test)}",
          flush=True)

    model = "random_forest"      # hybrid RF selected by CV
    selector_k = 800
    pos_label = label_set[1]

    def build_features(tr_docs, tr_lab, te_docs):
        Xt, Xe = transform_token_features(tr_docs, tr_lab, te_docs,
                                          vectorizer="binary",
                                          selector_k=selector_k)
        rules = mine_label_rules(tr_docs, tr_lab, label_set,
                                 k=500, max_rule=20, candidate=True)
        rt = rule_activation_features(tr_docs, rules, label_set)
        re_ = rule_activation_features(te_docs, rules, label_set)
        return np.hstack([Xt, rt]), np.hstack([Xe, re_]), rules

    # ---- Phase 8: threshold tuning on validation (LOCK) ----
    X_tr, X_va, rules = _build(X_train, y_train, X_val)
    clf = MODEL_REGISTRY["random_forest"]()
    clf.fit(X_tr, y_train)
    val_proba = clf.predict_proba(X_va)[:, 1]
    best_thresh, best_f1 = 0.5, -1.0
    for t in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        preds = [pos_label if p >= t else label_set[0] for p in val_proba]
        m = binary_classification_metrics(y_val, preds)
        print(f"  threshold={t:.2f} val_acc={m['accuracy']:.4f} "
              f"val_f1={m['f1_macro']:.4f} val_mcc={m['mcc']:.4f}", flush=True)
        if (m["f1_macro"] or 0.0) > best_f1:
            best_f1, best_thresh = m["f1_macro"], t
    print(f"LOCKED threshold={best_thresh:.2f} (validation only)", flush=True)

    # ---- Phase 10: FINAL UNTOUCHED TEST ----
    X_dev, X_fin, rules_final = _build(X_train + X_val, y_train + y_val, X_test)
    clf_final = MODEL_REGISTRY["random_forest"]()
    clf_final.fit(X_dev, y_train + y_val)
    fin_proba = clf_final.predict_proba(X_fin)[:, 1]
    fin_pred = [pos_label if p >= best_thresh else label_set[0]
                for p in fin_proba]
    final_metrics = binary_classification_metrics(y_test, fin_pred)
    final_metrics.update({"threshold": best_thresh, "n_rules": len(rules_final),
                          "classifier": "hybrid_rf_rules", "pos_label": pos_label})

    print("\n==== FINAL UNTOUCHED TEST (hybrid=RF + ISDS-X rule features) ====")
    for k in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "mcc",
              "balanced_accuracy"]:
        v = final_metrics.get(k)
        print(f"  {k} = {round(v, 4) if isinstance(v, float) else v}", flush=True)

    out_dir = ROOT / "results" / "showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "final_holdout.json").write_text(
        json.dumps({"experiment": "showcase_final_holdout",
                    "architecture": "hybrid_rf_rule_features",
                    "seed": seed, "threshold": best_thresh,
                    "splits": {"train": len(X_train), "val": len(X_val),
                               "test": len(X_test)},
                    "metrics": final_metrics, "n_rules": len(rules_final)},
                   indent=2, default=str), encoding="utf-8")
    print(f"saved: {out_dir / 'final_holdout.json'}", flush=True)
    return 0


def _build(tr_docs, tr_lab, te_docs):
    from isdsx.showcase import transform_token_features
    Xt, Xe = transform_token_features(tr_docs, tr_lab, te_docs,
                                      vectorizer="binary", selector_k=800)
    rules = mine_label_rules(tr_docs, tr_lab, sorted(set(tr_lab)),
                             k=500, max_rule=20, candidate=True)
    rt = rule_activation_features(tr_docs, rules, sorted(set(tr_lab)))
    re_ = rule_activation_features(te_docs, rules, sorted(set(tr_lab)))
    return np.hstack([Xt, rt]), np.hstack([Xe, re_]), rules


if __name__ == "__main__":
    raise SystemExit(main())