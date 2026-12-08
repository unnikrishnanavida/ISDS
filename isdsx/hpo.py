"""Hyperparameter optimization (Phase 10).

Applied to the ISDS-X SBPSO/rule-mining parameters on a held-out validation
split. Random search with a fixed seed is used (deterministic, reproducible)
rather than manual guessing; Bayesian optimization is documented as a possible
upgrade but is intentionally not required to demonstrate the pipeline.

The final model is re-trained on train+validation and scored on the unseen test
split so the selected parameters are evaluated honestly.
"""
from __future__ import annotations

import itertools
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from isdsx.core.configuration import load_config
from isdsx.evaluation.metrics import binary_classification_metrics, rule_statistics

ROOT = Path(__file__).resolve().parents[1]

SEARCH_SPACE: Dict[str, List[Any]] = {
    "k": [500, 700, 1000],
    "max_rule": [10, 20],
    "max_iter": [50, 100],
    "c1": [1.0],
    "c2": [1.0],
    "c3": [0.5, 1.0],
    "c4": [0.5, 1.0],
}


def _grid(space: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(space)
    combos = list(itertools.product(*(space[k] for k in keys)))
    return [dict(zip(keys, combo)) for combo in combos]


def _sample_random(space: Dict[str, List[Any]], n: int, rng: random.Random) -> List[Dict[str, Any]]:
    samples = []
    for _ in range(n):
        samples.append({k: rng.choice(v) for k, v in space.items()})
    return samples


def _evaluate_trial(params: Dict[str, Any], X_tr, y_tr, X_va, y_va, label_set,
                    workers: int) -> Dict[str, Any]:
    from isdsx.core import train as train_mod
    from isdsx.core import utils as utils_mod
    from isdsx.evaluation.reproducibility import set_seed
    set_seed(42)
    t0 = time.perf_counter()
    rules = train_mod.fit(
        X_tr, y_tr, k=params["k"], max_rule=params["max_rule"],
        particles=None, max_iter=params["max_iter"],
        c1=params["c1"], c2=params["c2"], c3=params["c3"], c4=params["c4"],
        seed=42, workers=workers)
    runtime = time.perf_counter() - t0
    preds = [utils_mod.predict_seq(seq, rules, label_set)[0] for seq in X_va]
    m = binary_classification_metrics(y_va, preds)
    m.update(rule_statistics(rules))
    return {"params": params, "runtime": runtime, **m}


def run_hpo_cli(args) -> None:
    from isdsx.cli import _activate_package, _record
    from isdsx.engine import load_encoded
    from isdsx.evaluation.reproducibility import set_seed
    from sklearn.model_selection import train_test_split

    _activate_package(getattr(args, "candidate", True))  # HPO targets ISDS-X
    config = load_config(args.config)
    seed = int(config["experiment"]["seed"])
    set_seed(seed)

    db, labels, _ = load_encoded(config["data"]["filepath"])
    label_set = sorted(set(labels))
    # 60/20/20 train/validation/test split.
    X_tr, X_hold, y_tr, y_hold = train_test_split(
        db, labels, test_size=0.4, random_state=seed)
    X_va, X_te, y_va, y_te = train_test_split(
        X_hold, y_hold, test_size=0.5, random_state=seed)

    n_trials = getattr(args, "n_trials", 8)
    rng = random.Random(seed)
    trials = _sample_random(SEARCH_SPACE, n_trials, rng)
    # Always include the baseline configuration as trial 0.
    baseline_params = {
        "k": int(config["mining"]["k"]),
        "max_rule": int(config["mining"]["max_rule"]),
        "max_iter": int(config["optimization"]["max_iter"]),
        "c1": float(config["optimization"]["c1"]),
        "c2": float(config["optimization"]["c2"]),
        "c3": float(config["optimization"]["c3"]),
        "c4": float(config["optimization"]["c4"]),
    }
    trials = [baseline_params] + [t for t in trials if t != baseline_params]

    results = []
    for params in trials:
        res = _evaluate_trial(params, X_tr, y_tr, X_va, y_va, label_set,
                              args.workers)
        results.append(res)
        print(f"trial k={params['k']} mr={params['max_rule']} "
              f"it={params['max_iter']} c3={params['c3']} c4={params['c4']} "
              f"val_acc={res['accuracy']:.4f} val_f1={res['f1_macro']:.4f} "
              f"rules={res['rule_count']} rt={res['runtime']:.1f}s")

    best = max(results, key=lambda r: (r["f1_macro"] or 0.0))
    print(f"\nBEST: {best['params']} val_f1={best['f1_macro']:.4f} "
          f"val_acc={best['accuracy']:.4f}")

    # Honest final evaluation on the held-out test split with best params.
    from ISDS import train as train_mod
    from ISDS import utils as utils_mod
    rules = train_mod.fit(
        X_tr + X_va, y_tr + y_va, k=best["params"]["k"],
        max_rule=best["params"]["max_rule"], particles=None,
        max_iter=best["params"]["max_iter"],
        c1=best["params"]["c1"], c2=best["params"]["c2"],
        c3=best["params"]["c3"], c4=best["params"]["c4"],
        seed=seed, workers=args.workers)
    preds = [utils_mod.predict_seq(seq, rules, label_set)[0] for seq in X_te]
    final = binary_classification_metrics(y_te, preds)
    final.update(rule_statistics(rules))
    print(f"FINAL test acc={final['accuracy']:.4f} f1={final['f1_macro']:.4f} "
          f"mcc={final['mcc']:.4f} rules={final['rule_count']}")

    payload = {
        "experiment": "hpo", "candidate": True, "seed": seed,
        "search_space": SEARCH_SPACE, "trials": results,
        "best_params": best["params"], "final_test": final,
    }
    path = _record("hpo", payload, subdir="hpo")
    print(f"saved: {path}")