"""Unified experiment engine used by the CLI and all experiment runners.

Reuses the ISDS algorithm through a thin adapter so every experiment shares
identical evaluation logic (project RULE 12/13 - one loader, one metrics path).

Package resolution:
  * legacy=True (default): imports the original `ISDS` package from the repo root.
  * legacy=False: caller must have inserted ``<root>/ISDS_X`` at the FRONT of
    ``sys.path`` so ``import ISDS`` resolves to the ISDS-X candidate package.
"""
from __future__ import annotations

import json
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from isdsx.reproducibility import set_seed
from isdsx.metrics import binary_classification_metrics, rule_statistics, summarize


def load_encoded(path: str | Path):
    """Parse 'label<TAB>tokens'; encode tokens to deterministic item ids."""
    from ISDS import utils
    db, labels, itemset, _ = utils.datainput(str(path))
    index = {it: i + 1 for i, it in enumerate(itemset)}
    encoded = [[index[c] for c in seq] for seq in db]
    return encoded, labels, itemset


def _perturb(seq, alphabet, fraction, rng):
    if not seq or fraction <= 0:
        return list(seq)
    out = list(seq)
    n = max(1, int(round(len(out) * fraction)))
    for _ in range(n):
        if not out:
            break
        op = rng.choice(["replace", "delete", "insert"])
        idx = rng.randrange(len(out))
        if op == "replace" and alphabet:
            out[idx] = rng.choice(alphabet)
        elif op == "delete":
            out.pop(idx)
        elif op == "insert" and alphabet:
            out.insert(idx, rng.choice(alphabet))
    return out


def run_pipeline(
    *,
    data_path: str | Path,
    legacy: bool = True,
    seed: int = 42,
    test_size: float = 0.2,
    k: int = 700,
    max_rule: int = 20,
    particles: int = 20,
    max_iter: int = 100,
    c1: float = 1, c2: float = 1, c3: float = 1, c4: float = 1,
    workers: int = 1,
    stratify: bool = False,
    noise: float = 0.0,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Run load->split->fit->predict->evaluate for the selected ISDS package.

    ``legacy=False`` requires ``<root>/ISDS_X`` to already be the first import
    path so ``import ISDS`` resolves to the candidate package.
    """
    from sklearn.model_selection import train_test_split
    set_seed(seed)
    from ISDS import utils, train as train_mod

    db, labels, itemset = load_encoded(Path(data_path))
    label_set = sorted(set(labels))

    s = labels if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        db, labels, test_size=test_size, random_state=seed, stratify=s)

    started = time.perf_counter()
    if legacy:
        # Original ISDS fit() only takes (seqs, labels, k, max_rule).
        rules = train_mod.fit(X_train, y_train, k=k, max_rule=max_rule)
    else:
        rules = train_mod.fit(X_train, y_train, k=k, max_rule=max_rule,
                              particles=particles, max_iter=max_iter,
                              c1=c1, c2=c2, c3=c3, c4=c4, seed=seed,
                              workers=workers)
    train_runtime = time.perf_counter() - started

    X_eval = X_test
    if noise > 0:
        rng = random.Random(seed + 100_003)
        alphabet = sorted({t for seq in X_train for t in seq})
        X_eval = [_perturb(seq, alphabet, noise, rng) for seq in X_test]

    pstart = time.perf_counter()
    predictions = [utils.predict_seq(seq, rules, label_set)[0] for seq in X_eval]
    predict_runtime = time.perf_counter() - pstart

    metrics = binary_classification_metrics(y_test, predictions)
    metrics["train_runtime"] = train_runtime
    metrics["predict_runtime"] = predict_runtime
    metrics["runtime_total"] = train_runtime + predict_runtime
    metrics.update(rule_statistics(rules))

    if not quiet:
        acc = metrics.get("accuracy")
        print(f"seed={seed} legacy={legacy} acc={acc:.6f} rules="
              f"{metrics.get('rule_count')} rt={train_runtime:.1f}s")

    return {
        "seed": seed, "noise": noise, "legacy": legacy,
        "nsamples_dataset": len(db), "nitems": len(itemset),
        "metrics": metrics, "rules": rules,
        "y_test": list(y_test), "predictions": list(predictions),
    }


def hash_rules(rules) -> int:
    """Stable fingerprint of a rule set (for determinism checks)."""
    parts = []
    for r in rules:
        parts.append((str(r.label), tuple(r.pattern),
                      tuple(sorted(r.pos_cover_set)),
                      tuple(sorted(r.neg_cover_set))))
    return hash(tuple(parts)) if parts else 0


def git_head() -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"],
                           capture_output=True, text=True, check=False,
                           cwd=str(Path(__file__).resolve().parents[1]))
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def git_dirty() -> Optional[bool]:
    """Return whether tracked files differ from HEAD, or None outside Git."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=False,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        return bool(result.stdout.strip()) if result.returncode == 0 else None
    except Exception:
        return None


def timestamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def metric_summary(records, field):
    return summarize(records, field)


def save_record(path: str | Path, payload: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str, sort_keys=True)