from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The candidate package lives at ISDS_X/ISDS (pack layout used `drop_in/ISDS`).
CANDIDATE_PACKAGE_DIR = ROOT
if str(CANDIDATE_PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(CANDIDATE_PACKAGE_DIR))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score
from sklearn.model_selection import train_test_split

from ISDS.train import fit
from ISDS.utils import datainput, predict_seq


def run_once(dataset: Path, seed: int, test_size: float = 0.2, workers: int = 1,
             max_iter: int = 100, particles: int = 20, noise: float = 0.0):
    random.seed(seed)
    np.random.seed(seed)
    db, labels, _, _ = datainput(str(dataset))
    X_train, X_test, y_train, y_test = train_test_split(
        db, labels, test_size=test_size, random_state=seed, stratify=None
    )
    rules = fit(X_train, y_train, k=700, max_rule=20, particles=particles,
                max_iter=max_iter, seed=seed, workers=workers)

    if noise:
        rng = random.Random(seed + 100003)
        alphabet = sorted({token for seq in X_train for token in seq})
        X_eval = [_perturb(seq, alphabet, noise, rng) for seq in X_test]
    else:
        X_eval = X_test

    labels_set = sorted(set(labels))
    started = time.perf_counter()
    predictions = [predict_seq(seq, rules, labels_set)[0] for seq in X_eval]
    predict_time = time.perf_counter() - started
    return {
        "seed": seed,
        "noise": noise,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(precision_score(y_test, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, predictions)),
        "rule_count": len(rules),
        "average_rule_length": float(sum(len(r.pattern) for r in rules) / len(rules)) if rules else 0.0,
        "prediction_seconds": predict_time,
    }


def _perturb(seq, alphabet, fraction, rng):
    if not seq or fraction <= 0:
        return list(seq)
    result = list(seq)
    n = max(1, int(round(len(result) * fraction)))
    for _ in range(n):
        if not result:
            break
        op = rng.choice(["replace", "delete", "insert"])
        idx = rng.randrange(len(result))
        if op == "replace" and alphabet:
            result[idx] = rng.choice(alphabet)
        elif op == "delete":
            result.pop(idx)
        elif op == "insert" and alphabet:
            result.insert(idx, rng.choice(alphabet))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / ".." / "dataset" / "question.txt"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--particles", type=int, default=20)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--output", default="results/isdsx_runs.json")
    args = parser.parse_args()
    dataset = Path(args.dataset).resolve()
    records = [run_once(dataset, seed, workers=args.workers, max_iter=args.max_iter,
                        particles=args.particles, noise=args.noise) for seed in args.seeds]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
