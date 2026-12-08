"""Conventional-model comparison (Phase 19).

Compares ISDS(-X) rules with standard scikit-learn classifiers using the same
train/test split and metric path. Note the interpretability difference: the
comparison is about predictive performance only.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from isdsx.core.configuration import load_config
from isdsx.evaluation.metrics import binary_classification_metrics, summarize

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]

_MODELS = [
    ("decision_tree", "DecisionTreeClassifier"),
    ("random_forest", "RandomForestClassifier"),
    ("knn", "KNeighborsClassifier"),
    ("svm", "SVC"),
    ("naive_bayes", "GaussianNB"),
]


def _token_matrix(X, alphabet=None):
    """Bag-of-token-presence binary feature matrix.

    When ``alphabet`` is provided, both matrices use that same alphabet so
    train/test feature dimensions match. Otherwise the alphabet is the union of
    tokens in X.
    """
    import numpy as np
    if alphabet is None:
        alphabet = sorted({t for seq in X for t in seq})
    index = {t: i for i, t in enumerate(alphabet)}
    M = np.zeros((len(X), len(alphabet)), dtype=np.float32)
    for i, seq in enumerate(X):
        for t in seq:
            j = index.get(t)
            if j is not None:
                M[i, j] = 1.0
    return M, alphabet


def run_compare_cli(args) -> None:
    from sklearn.model_selection import train_test_split
    from isdsx.evaluation.reproducibility import set_seed
    from isdsx.engine import load_encoded
    from isdsx.cli import _activate_package, _record

    _activate_package(getattr(args, "candidate", False))
    config = load_config(ROOT / "configs" / "baseline.yaml")
    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    db, labels, _ = load_encoded(config["data"]["filepath"])
    label_set = sorted(set(labels))
    X_train, X_test, y_train, y_test = train_test_split(
        db, labels, test_size=float(config["data"]["test_size"]),
        random_state=seed)

    rows: List[Dict[str, Any]] = []

    # ISDS / ISDS-X rule-based result.
    from isdsx.engine import run_pipeline
    for legacy, tag in ((True, "isds_original"), (False, "isds_x")):
        _activate_package(not legacy)
        res = run_pipeline(
            data_path=config["data"]["filepath"], legacy=legacy,
            seed=seed, test_size=float(config["data"]["test_size"]),
            k=int(config["mining"]["k"]), max_rule=int(config["mining"]["max_rule"]),
            particles=int(config["optimization"]["particles"]),
            max_iter=int(config["optimization"]["max_iter"]),
            c1=1.0, c2=1.0, c3=1.0, c4=1.0, workers=1, quiet=True)
        rows.append({"model": tag, "interpretable": True,
                     **res["metrics"]})

    # Conventional models on token-presence features.
    # Conventional models on token-presence features (shared alphabet so
    # train/test feature counts match).
    from isdsx.compare import _token_matrix
    X_tr_f, _alphabet = _token_matrix(X_train, None)
    X_te_f, _ = _token_matrix(X_test, _alphabet)
    from sklearn import tree, ensemble, neighbors, svm, naive_bayes
    registry = {
        "decision_tree": tree.DecisionTreeClassifier(random_state=seed),
        "random_forest": ensemble.RandomForestClassifier(n_estimators=100,
                                                         random_state=seed),
        "knn": neighbors.KNeighborsClassifier(),
        "svm": svm.SVC(gamma="auto"),
        "naive_bayes": naive_bayes.GaussianNB(),
    }
    for name in [n for n, _ in _MODELS]:
        clf = registry[name]
        t0 = time.perf_counter()
        clf.fit(X_tr_f, y_train)
        preds = clf.predict(X_te_f)
        runtime = time.perf_counter() - t0
        m = binary_classification_metrics(y_test, preds)
        m["runtime_total"] = runtime
        rows.append({"model": name, "interpretable": False, **m})

    payload = {"experiment": "compare", "seed": seed, "rows": rows,
               "feature_space": "token_presence_binary (conventional models only)"}
    path = _record("compare", payload, subdir="compare")
    print(f"{'model':<18}{'acc':>8}{'f1':>8}{'mcc':>8}{'rt(s)':>9}")
    for r in rows:
        print(f"{r['model']:<18}{r.get('accuracy'):>8.4f}"
              f"{r.get('f1_macro'):>8.4f}{r.get('mcc'):>8.4f}"
              f"{r.get('runtime_total'):>9.3f}")
    print(f"saved: {path}")


if __name__ == "__main__":
    run_compare_cli(type("A", (), {"candidate": False}))