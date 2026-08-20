"""Showcase experiment driver (Phases 2-11). Part 1: setup + CV grid."""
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


def _cv_plain(X_pool, y_pool, label_set, vec, model, seed, k=800):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows = []
    for tr, te in skf.split(X_pool, y_pool):
        tr_d = [X_pool[i] for i in tr]
        tr_l = [y_pool[i] for i in tr]
        te_d = [X_pool[i] for i in te]
        te_l = [y_pool[i] for i in te]
        Xt, Xe = transform_token_features(tr_d, tr_l, te_d,
                                          vectorizer=vec, selector_k=k)
        clf = MODEL_REGISTRY[model]()
        clf.fit(Xt, tr_l)
        rows.append(binary_classification_metrics(te_l, clf.predict(Xe)))
    return rows


def _cv_hybrid(X_pool, y_pool, label_set, model, seed, k=800):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    rows = []
    for tr, te in skf.split(X_pool, y_pool):
        tr_d = [X_pool[i] for i in tr]
        tr_l = [y_pool[i] for i in tr]
        te_d = [X_pool[i] for i in te]
        te_l = [y_pool[i] for i in te]
        Xt, Xe = transform_token_features(tr_d, tr_l, te_d,
                                          vectorizer="binary", selector_k=k)
        rules = mine_label_rules(tr_d, tr_l, label_set, k=500, max_rule=20,
                                 candidate=True)
        rt = rule_activation_features(tr_d, rules, label_set)
        re_ = rule_activation_features(te_d, rules, label_set)
        Xt = np.hstack([Xt, rt])
        Xe = np.hstack([Xe, re_])
        clf = MODEL_REGISTRY[model]()
        clf.fit(Xt, tr_l)
        m = binary_classification_metrics(te_l, clf.predict(Xe))
        m["n_rules"] = len(rules)
        rows.append(m)
    return rows


def main() -> None:
    from sklearn.model_selection import train_test_split

    config = load_config(ROOT / "configs" / "baseline.yaml")
    seed = 42
    data_path = ROOT / config["data"]["filepath"]
    db, labels, _ = load_encoded(data_path)
    print(f"dataset: {len(db)} samples, {len(set(labels))} classes", flush=True)

    X_pool, X_test, y_pool, y_test = train_test_split(
        db, labels, test_size=0.15, random_state=seed, stratify=labels)
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.15, random_state=seed, stratify=y_pool)
    print(f"train={len(X_train)} val={len(X_val)} test={len(X_test)}",
          flush=True)
    label_set = sorted(set(labels))

    all_scores = {}
    for vec in ["binary", "tfidf"]:
        for model in ["random_forest", "hist_gradient", "gradient", "logistic"]:
            rows = _cv_plain(X_pool, y_pool, label_set, vec, model, seed)
            summ = {f: summarize(rows, f) for f in ["accuracy", "f1_macro", "mcc"]}
            key = f"{vec}_{model}"
            all_scores[key] = {f: round(summ[f]["mean"], 4) for f in summ}
            print(f"CV [{key:<20}] "
                  f"acc={summ['accuracy']['mean']:.4f}+/-{summ['accuracy']['std']:.4f} "
                  f"f1={summ['f1_macro']['mean']:.4f} "
                  f"mcc={summ['mcc']['mean']:.4f}", flush=True)

    for model in ["hist_gradient", "random_forest"]:
        rows = _cv_hybrid(X_pool, y_pool, label_set, model, seed)
        summ = {f: summarize(rows, f) for f in ["accuracy", "f1_macro", "mcc"]}
        key = f"hybrid_{model}"
        all_scores[key] = {f: round(summ[f]["mean"], 4) for f in summ}
        print(f"CV [{key:<20}] "
              f"acc={summ['accuracy']['mean']:.4f}+/-{summ['accuracy']['std']:.4f} "
              f"f1={summ['f1_macro']['mean']:.4f} "
              f"mcc={summ['mcc']['mean']:.4f} "
              f"rules={int(np.mean([r['n_rules'] for r in rows]))}", flush=True)

    best_key = max(all_scores, key=lambda k: all_scores[k]["f1_macro"])
    print(f"\nBEST CV: {best_key} f1={all_scores[best_key]['f1_macro']}",
          flush=True)

    # Persist intermediate CV results so a partial run is not lost.
    out_dir = ROOT / "results" / "showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cv_grid.json").write_text(
        json.dumps(all_scores, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()