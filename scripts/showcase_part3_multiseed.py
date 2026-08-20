"""Multi-seed stability of the final hybrid ISDS-X pipeline (Phase 13).

Runs the same hybrid RF + rule-feature architecture over several seeds, each
with its own nested train/val/test split and threshold selected on validation,
and reports mean +/- std (never a single lucky run).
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
from isdsx.metrics import binary_classification_metrics, summarize


def _build(tr_docs, tr_lab, te_docs, label_set, k=500, selector_k=800):
    Xt, Xe = transform_token_features(tr_docs, tr_lab, te_docs,
                                      vectorizer="binary", selector_k=selector_k)
    rules = mine_label_rules(tr_docs, tr_lab, label_set, k=k, max_rule=20,
                             candidate=True)
    rt = rule_activation_features(tr_docs, rules, label_set)
    re_ = rule_activation_features(te_docs, rules, label_set)
    return np.hstack([Xt, rt]), np.hstack([Xe, re_]), rules


def run_seed(db, labels, seed, label_set) -> dict:
    from sklearn.model_selection import train_test_split
    X_pool, X_test, y_pool, y_test = train_test_split(
        db, labels, test_size=0.15, random_state=seed, stratify=labels)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.15, random_state=seed, stratify=y_pool)
    pos_label = label_set[1]

    X_tr, X_va, _ = _build(X_train, y_train, X_val, label_set)
    clf = MODEL_REGISTRY["random_forest"]()
    clf.fit(X_tr, y_train)
    val_proba = clf.predict_proba(X_va)[:, 1]
    best_t, best_f1 = 0.5, -1.0
    for t in [0.40, 0.45, 0.50, 0.55, 0.60]:
        preds = [pos_label if p >= t else label_set[0] for p in val_proba]
        m = binary_classification_metrics(y_val, preds)
        if (m["f1_macro"] or 0.0) > best_f1:
            best_t, best_f1 = t, m["f1_macro"]

    X_dev, X_fin, rules_fin = _build(X_train + X_val, y_train + y_val,
                                     X_test, label_set)
    clf_final = MODEL_REGISTRY["random_forest"]()
    clf_final.fit(X_dev, y_train + y_val)
    fin_proba = clf_final.predict_proba(X_fin)[:, 1]
    fin_pred = [pos_label if p >= best_t else label_set[0] for p in fin_proba]
    m = binary_classification_metrics(y_test, fin_pred)
    m.update({"seed": seed, "threshold": best_t, "n_rules": len(rules_fin)})
    return m


def main() -> None:
    config = load_config(ROOT / "configs" / "baseline.yaml")
    seeds = [42, 43, 44, 45, 46]
    db, labels, _ = load_encoded(ROOT / config["data"]["filepath"])
    label_set = sorted(set(labels))

    rows = [run_seed(db, labels, s, label_set) for s in seeds]
    summary = {f: summarize(rows, f)
               for f in ["accuracy", "precision_macro", "recall_macro",
                         "f1_macro", "mcc", "balanced_accuracy", "n_rules"]}

    print("== Multi-seed stability (hybrid RF + ISDS-X rules) ==", flush=True)
    for r in rows:
        print(f"  seed={r['seed']:<3} acc={r['accuracy']:.4f} "
              f"f1={r['f1_macro']:.4f} mcc={r['mcc']:.4f} "
              f"thr={r['threshold']:.2f} rules={r['n_rules']}", flush=True)
    print("\nSummary (mean +/- std):", flush=True)
    for k, s in summary.items():
        print(f"  {k}: {s['mean']:.4f} +/- {s['std']:.4f}  "
              f"[{s['min']:.4f}, {s['max']:.4f}]", flush=True)

    out_dir = ROOT / "results" / "showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "multiseed_hybrid.json").write_text(
        json.dumps({"experiment": "showcase_multiseed_hybrid",
                    "seeds": seeds, "rows": rows, "summary": summary},
                   indent=2, default=str), encoding="utf-8")
    print(f"saved: {out_dir / 'multiseed_hybrid.json'}", flush=True)


if __name__ == "__main__":
    main()