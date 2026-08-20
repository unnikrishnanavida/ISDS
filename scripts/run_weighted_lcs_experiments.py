"""Weighted vs ordinary LCS experiment driver (Abstract Phases 13-17).

Variants: A_plain_ds, B_weighted_ds, C_plain_hybrid, D_weighted_hybrid.
Runs 5-fold CV ablation + 5-seed holdout; TF-IDF fit train-only (no leakage).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isdsx.config import load_config
from isdsx.engine import load_encoded
from isdsx.showcase import (MODEL_REGISTRY, mine_label_rules,
                            transform_token_features, rule_activation_features)
from isdsx.tfidf_weights import TfidfWeights
from isdsx.weighted_lcs import make_weighted_lcs
from isdsx.decision_set import DecisionSet
from isdsx.metrics import binary_classification_metrics, summarize


def build_matcher(train_docs, use_weighted):
    if not use_weighted:
        return None
    tw = TfidfWeights()
    tw.fit(train_docs)
    return make_weighted_lcs(tw.token_weights(), default_weight=tw.default_weight)


def decision_set_eval(tr_docs, tr_lab, te_docs, te_lab, label_set, use_weighted):
    matcher = build_matcher(tr_docs, use_weighted)
    rules = mine_label_rules(tr_docs, tr_lab, label_set, k=500, max_rule=20,
                             candidate=True)
    ds = DecisionSet(rules, label_set, matcher=matcher)
    m = binary_classification_metrics(te_lab, ds.predict(te_docs))
    m["n_rules"] = len(rules)
    return m


def hybrid_eval(tr_docs, tr_lab, te_docs, te_lab, label_set, use_weighted):
    matcher = build_matcher(tr_docs, use_weighted)
    rules = mine_label_rules(tr_docs, tr_lab, label_set, k=500, max_rule=20,
                             candidate=True)
    Xt, Xe = transform_token_features(tr_docs, tr_lab, te_docs,
                                      vectorizer="binary", selector_k=800)
    rt = rule_activation_features(tr_docs, rules, label_set, matcher=matcher)
    re_ = rule_activation_features(te_docs, rules, label_set, matcher=matcher)
    clf = MODEL_REGISTRY["random_forest"]()
    clf.fit(np.hstack([Xt, rt]), tr_lab)
    m = binary_classification_metrics(te_lab, clf.predict(np.hstack([Xe, re_])))
    m["n_rules"] = len(rules)
    return m


def main():
    from sklearn.model_selection import train_test_split, StratifiedKFold
    config = load_config(ROOT / "configs" / "baseline.yaml")
    db, labels, _ = load_encoded(ROOT / config["data"]["filepath"])
    label_set = sorted(set(labels))
    seeds = [42, 43, 44, 45, 46]

    variants = {
        "A_plain_ds": lambda trd, trl, ted, tel: decision_set_eval(
            trd, trl, ted, tel, label_set, False),
        "B_weighted_ds": lambda trd, trl, ted, tel: decision_set_eval(
            trd, trl, ted, tel, label_set, True),
        "C_plain_hybrid": lambda trd, trl, ted, tel: hybrid_eval(
            trd, trl, ted, tel, label_set, False),
        "D_weighted_hybrid": lambda trd, trl, ted, tel: hybrid_eval(
            trd, trl, ted, tel, label_set, True),
    }

    print("== 5-fold CV ablation ==", flush=True)
    cv_results = {}
    for name, fn in variants.items():
        rows = []
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        for tr_idx, te_idx in skf.split(db, labels):
            rows.append(fn([db[i] for i in tr_idx], [labels[i] for i in tr_idx],
                           [db[i] for i in te_idx], [labels[i] for i in te_idx]))
        summ = {f: summarize(rows, f) for f in ["accuracy", "f1_macro", "mcc"]}
        cv_results[name] = {f: round(summ[f]["mean"], 4) for f in summ}
        print(f"  {name:<18} acc={cv_results[name]['accuracy']:.4f}"
              f" f1={cv_results[name]['f1_macro']:.4f}"
              f" mcc={cv_results[name]['mcc']:.4f}", flush=True)

    print("\n== Multi-seed holdout ==", flush=True)
    multiseed = {}
    for name in ["A_plain_ds", "B_weighted_ds", "C_plain_hybrid", "D_weighted_hybrid"]:
        rows = []
        for seed in seeds:
            X_pool, X_test, y_pool, y_test = train_test_split(
                db, labels, test_size=0.15, random_state=seed, stratify=labels)
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_pool, y_pool, test_size=0.15, random_state=seed, stratify=y_pool)
            m = variants[name](X_tr + X_val, y_tr + y_val, X_test, y_test)
            m["seed"] = seed
            rows.append(m)
        summ = {f: summarize(rows, f) for f in ["accuracy", "f1_macro", "mcc"]}
        multiseed[name] = {f: round(summ[f]["mean"], 4) for f in summ}
        print(f"  {name:<18} acc={multiseed[name]['accuracy']:.4f}"
              f" f1={multiseed[name]['f1_macro']:.4f}"
              f" mcc={multiseed[name]['mcc']:.4f}", flush=True)

    out_dir = ROOT / "results" / "weighted_lcs"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "weighted_lcs_results.json"
    path.write_text(json.dumps({"experiment": "weighted_lcs_comparison",
                                "cv": cv_results, "multiseed": multiseed},
                               indent=2, default=str), encoding="utf-8")
    print(f"saved: {path}", flush=True)


if __name__ == "__main__":
    main()