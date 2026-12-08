"""Hybrid ISDS-X + classifier showcase (Showcase Phase 4 core).

Pipeline:
    raw tokens
      -> feature representation (fit on train only, optional chi2 selection)
      -> ISDS-X rule engine (mines rules, derives RULE ACTIVATION features)
      -> append rule features to token features
      -> strong ML classifier (RandomForest / HistGB / ...)
      -> predict + per-token/per-rule explanation

Rule features preserve the ISDS-X contribution while a stronger classifier
exploits information the rule learner misses. All transforms and rule mining
are fit ONLY on training data (no leakage).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from isdsx.features.representations import count_matrix, tfidf_matrix, length_stats
from isdsx.evaluation.metrics import binary_classification_metrics

MODEL_REGISTRY = {
    "logistic": lambda: LogisticRegression(max_iter=2000),
    "linear_svm": lambda: LinearSVC(max_iter=5000),
    "svm": lambda: SVC(gamma="auto", probability=True),
    "decision_tree": lambda: DecisionTreeClassifier(max_depth=12),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200,
                                                    random_state=42),
    "extra_trees": lambda: ExtraTreesClassifier(n_estimators=200,
                                                random_state=42),
    "gradient": lambda: GradientBoostingClassifier(random_state=42),
    "hist_gradient": lambda: HistGradientBoostingClassifier(random_state=42),
}

# Number of appended length-statistic columns.
NUM_LENGTH_FEATURES = 3


def _join(docs):
    return [" ".join(str(t) for t in d) for d in docs]


def transform_token_features(tr_docs, tr_labels, te_docs, *,
                             vectorizer: str = "binary",
                             selector_k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Token representation + length stats. Optional chi2 selection fit on train."""
    from sklearn.feature_selection import SelectKBest, chi2

    tr_str = _join(tr_docs)
    te_str = _join(te_docs)

    if vectorizer == "tfidf":
        vec, _ = tfidf_matrix(tr_docs, None)
    elif vectorizer == "count":
        vec, _ = count_matrix(tr_docs, binary=False)
    else:
        vec, _ = count_matrix(tr_docs, binary=True)

    X_tr = vec.transform(tr_str)
    X_te = vec.transform(te_str)

    if selector_k is not None:
        sel = SelectKBest(chi2, k=selector_k).fit(X_tr, tr_labels)
        X_tr = sel.transform(X_tr)
        X_te = sel.transform(X_te)

    X_tr = np.asarray(X_tr.toarray(), dtype=np.float32)
    X_te = np.asarray(X_te.toarray(), dtype=np.float32)
    X_tr = np.hstack([X_tr, length_stats(tr_docs).astype(np.float32)])
    X_te = np.hstack([X_te, length_stats(te_docs).astype(np.float32)])
    return X_tr, X_te


def mine_label_rules(seqs, labels, label_set, k=700, max_rule=20,
                     candidate: bool = True):
    """Mine rules for every class using the selected ISDS(-X) DPMinier."""
    if candidate:
        from isdsx.core.utils import split_by_label
        from isdsx.core.dpminer import DPMinier
    else:
        from ISDS.utils import split_by_label
        from ISDS.dpminer import DPMinier
    all_rules = []
    for label in label_set:
        obj, other = split_by_label(seqs, labels, label)
        miner = DPMinier(obj, other, label)
        all_rules.extend(miner.run(k, max_rule))
    return all_rules


def rule_activation_features(docs, rules, label_set, matcher=None) -> np.ndarray:
    """Per-row rule-activation features: best score and fire count per label.

    Returns (n, 2*n_classes) float32 array appended to token features.
    ``matcher``: optional callable score(seq, pattern, precision, max_score);
    if None, uses the ordinary ISDS LCS scorer. Passing a WeightedLCS instance
    routes the rule matching through the weighted scorer (abstract alignment).
    """
    from isdsx.core import utils
    label_set = list(label_set)
    n_classes = len(label_set)
    out = np.zeros((len(docs), 2 * n_classes), dtype=np.float32)
    label_rules = {}
    for r in rules:
        label_rules.setdefault(str(r.label), []).append(r)

    if matcher is None:
        def _score(seq, pat, prec, mx):
            return utils.LCS(seq, pat, prec, mx)
    else:
        _score = matcher.score

    for i, doc in enumerate(docs):
        for ci, lab in enumerate(label_set):
            lab_rules = label_rules.get(lab, [])
            best = 0.0
            fire = 0
            for r in lab_rules:
                score = _score(doc, r.pattern, getattr(r, "precision", 0.0), best)
                if score > best:
                    best = score
                if score > 0:
                    fire += 1
            out[i, ci] = best
            out[i, n_classes + ci] = fire
    return out


def run_model_cv(docs, labels, *, models=None, vectorizer="binary",
                 selector_k=None, n_folds=5, seed=42) -> Dict[str, Any]:
    """Stratified CV over several models with one shared representation.

    Feature vectorization/selection is fit on each training fold only.
    Returns per-model per-fold metrics dict.
    """
    from sklearn.model_selection import StratifiedKFold
    models = models or ["logistic", "random_forest", "hist_gradient",
                        "decision_tree", "extra_trees"]
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    results = {m: [] for m in models}
    for fold, (tr, te) in enumerate(skf.split(docs, labels)):
        tr_docs = [docs[i] for i in tr]
        tr_lab = [labels[i] for i in tr]
        te_docs = [docs[i] for i in te]
        te_lab = [labels[i] for i in te]
        X_tr, X_te = transform_token_features(
            tr_docs, tr_lab, te_docs, vectorizer=vectorizer, selector_k=selector_k)
        for model in models:
            clf = MODEL_REGISTRY[model]()
            clf.fit(X_tr, tr_lab)
            preds = clf.predict(X_te)
            m = binary_classification_metrics(te_lab, preds)
            m["fold"] = fold
            results[model].append(m)
    return {"vectorizer": vectorizer, "selector_k": selector_k,
            "models": results, "n_folds": n_folds, "seed": seed}


def fit_hybrid(tr_docs, tr_labels, te_docs, te_labels, *, model="hist_gradient",
               vectorizer="binary", selector_k=None, k_mining=700,
               max_rule=20, add_rule_features: bool = True) -> Dict[str, Any]:
    """Fit hybrid ISDS-X rules + classifier on train; evaluate on test.

    Returns final metrics, the rules, predictions, probabilities, and the label
    order (classes_0/classes_1 mapping). Everything is fit on train only.
    """
    label_set = sorted(set(tr_labels))
    X_tr, X_te = transform_token_features(
        tr_docs, tr_labels, te_docs, vectorizer=vectorizer, selector_k=selector_k)

    rules = []
    if add_rule_features:
        rules = mine_label_rules(tr_docs, tr_labels, label_set,
                                 k=k_mining, max_rule=max_rule, candidate=True)
        rule_tr = rule_activation_features(tr_docs, rules, label_set)
        rule_te = rule_activation_features(te_docs, rules, label_set)
        X_tr = np.hstack([X_tr, rule_tr])
        X_te = np.hstack([X_te, rule_te])
    else:
        # Still mine rules (for the explainability report) but do not add them.
        rules = mine_label_rules(tr_docs, tr_labels, label_set,
                                 k=k_mining, max_rule=max_rule, candidate=True)

    clf = MODEL_REGISTRY[model]()
    clf.fit(X_tr, tr_labels)
    preds = clf.predict(X_te)
    proba = None
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(X_te)
    metrics = binary_classification_metrics(te_labels, preds)

    return {
        "classifier": model, "vectorizer": vectorizer, "selector_k": selector_k,
        "metrics": metrics, "rules": rules, "predictions": list(preds),
        "probability": proba.tolist() if proba is not None else None,
        "label_set": label_set, "clf": clf,
        "n_token_features": X_tr.shape[1] - (2 * len(label_set) if add_rule_features else 0),
    }