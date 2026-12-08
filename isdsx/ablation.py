"""Ablation study runner (Phase 11).

Controlled versions built by swapping candidate components:
    A = original ISDS (legacy package)
    B = deterministic candidate alone
    C = B + multi-objective fitness
    D = C + adaptive SBPSO
    E = D + local-search refinement

Every variant is evaluated with the identical evaluation path. The original
ISDS package is never modified; variants C-E run inside the ISDS_X candidate.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from isdsx.core.configuration import load_config
from isdsx.evaluation.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

ABLATION_VARIANTS = [
    {"name": "A_original", "candidate": False, "objective": "default",
     "adaptive": False, "local_search": False},
    {"name": "B_deterministic", "candidate": True, "objective": "default",
     "adaptive": False, "local_search": False},
    {"name": "C_multiobjective", "candidate": True, "objective": "multi",
     "adaptive": False, "local_search": False},
    {"name": "D_adaptive", "candidate": True, "objective": "multi",
     "adaptive": True, "local_search": False},
    {"name": "E_localsearch", "candidate": True, "objective": "multi",
     "adaptive": True, "local_search": True},
]


def _objective(which: str):
    """Return a fitness callable or None for the default objective."""
    if which == "multi":
        from isdsx.core.objectives import make_objective
        return make_objective(alpha=1.0, beta=0.3, gamma=0.1,
                              lambda_c=0.33, mu=0.05)
    return None


def _evaluate_variant(variant: Dict[str, Any], p: Dict[str, Any], seed: int,
                      workers: int) -> Dict[str, Any]:
    """Train with the correct objective/adaptive/local-search settings and
    evaluate with the standard metrics path."""
    from sklearn.model_selection import train_test_split
    from isdsx.evaluation.reproducibility import set_seed
    from isdsx.evaluation.metrics import binary_classification_metrics, rule_statistics
    from isdsx.engine import load_encoded
    import time

    set_seed(seed)
    db, labels, _ = load_encoded(p["data_path"])
    label_set = sorted(set(labels))
    X_train, X_test, y_train, y_test = train_test_split(
        db, labels, test_size=p["test_size"], random_state=seed)

    t0 = time.perf_counter()
    if not variant["candidate"]:
        from ISDS import train as train_mod
        from ISDS import utils as utils_mod
        rules = train_mod.fit(X_train, y_train, k=p["k"], max_rule=p["max_rule"])
        preds = [utils_mod.predict_seq(seq, rules, label_set)[0]
                 for seq in X_test]
    else:
        from isdsx.core import train as train_mod
        from isdsx.core import utils as utils_mod
        from isdsx.core.train import fit_ex
        objective = _objective(variant["objective"])
        rules = fit_ex(
            X_train, y_train, k=p["k"], max_rule=p["max_rule"],
            max_iter=p["max_iter"], c1=p["c1"], c2=p["c2"], c3=p["c3"],
            c4=p["c4"], seed=seed, workers=workers,
            adaptive=variant["adaptive"], use_local_search=variant["local_search"],
            objective=objective)
        preds = [utils_mod.predict_seq(seq, rules, label_set)[0]
                 for seq in X_test]
    runtime = time.perf_counter() - t0

    metrics = binary_classification_metrics(y_test, preds)
    metrics["runtime_total"] = runtime
    metrics.update(rule_statistics(rules))
    return {"seed": seed, **metrics}


def run_ablation_cli(args) -> None:
    from isdsx.cli import _load_params, _record, _activate_package
    _activate_package(True)  # candidate needed for ISDS_X imports below
    config_path = getattr(args, "config", None) or str(ROOT / "configs" / "baseline.yaml")
    config = load_config(config_path)
    p = _load_params(config)

    seeds = [42, 43, 44]
    rows: List[Dict[str, Any]] = []
    for variant in ABLATION_VARIANTS:
        _activate_package(variant["candidate"])
        variant_results = [
            _evaluate_variant(variant, p, seed, args.workers) for seed in seeds
        ]
        fields = ["accuracy", "f1_macro", "mcc", "rule_count",
                  "average_rule_length", "runtime_total"]
        summary = {f: summarize(variant_results, f) for f in fields}
        rows.append({"variant": variant["name"], "summary": summary,
                     "runs": variant_results})

    payload = {"experiment": "ablation", "seeds": list(seeds),
               "variants": [v["name"] for v in ABLATION_VARIANTS],
               "rows": rows}
    path = _record("ablation", payload, subdir="ablation")
    header = f"{'Variant':<18}{'acc':>8}{'f1':>8}{'mcc':>8}{'rules':>7}{'rt(s)':>9}"
    print(header)
    for r in rows:
        s = r["summary"]
        print(f"{r['variant']:<18}{s['accuracy']['mean']:>8.4f}"
              f"{s['f1_macro']['mean']:>8.4f}{s['mcc']['mean']:>8.4f}"
              f"{s['rule_count']['mean']:>7.1f}{s['runtime_total']['mean']:>9.1f}")
    print(f"saved: {path}")


if __name__ == "__main__":
    run_ablation_cli(type("A", (), {"config": None, "workers": 1}))