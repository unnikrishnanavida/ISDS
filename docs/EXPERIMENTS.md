# EXPERIMENTS — How to run every phase

All commands run from the repository root. Set `TQDM_DISABLE=1` to silence
progress bars in non-interactive shells.

## Phase 12 — Multi-seed

```bash
python -m isdsx multiseed --seeds 42 43 44 45 46 47 48 49
python -m isdsx multiseed --seeds 42 43 44 45 46 47 48 49 --candidate
```

Writes `results/multiseed/multiseed_<tag>_42_49.json` (per-seed rows + summary).

## Phase 30 — Statistical validation

```bash
python -m isdsx stats --metric accuracy
```

Uses the multiseed records for a paired t-test, Wilcoxon, bootstrap CI, Cohen's d.

## Phase 13 — Cross validation

```bash
python -m isdsx crossval --folds 5
python -m isdsx crossval --folds 5 --candidate
```

## Phase 14 — Robustness (noise)

```bash
python -m isdsx robustness --candidate --noise 0.0 0.05 0.10 0.20
python scripts\run_robustness_standalone.py legacy 0.0 0.05 0.10 0.20
```

The standalone runner saves incrementally (survives long runs).

## Phase 11 — Ablation

```bash
python -m isdsx ablation
```

Variants: A=original, B=deterministic, C=multi-objective, D=adaptive, E=local search.

## Phase 19 — Compare against conventional models

```bash
python -m isdsx compare
```

Compares ISDS/ISDS-X with DecisionTree, RandomForest, KNN, SVM, NaiveBayes on
token-presence features.

## Phase 8 — Feature selection

```bash
python -m isdsx features --top-k 30
```

Token-level mutual information ranking + full vs filtered comparison.

## Phase 10 — Hyperparameter optimization

```bash
python -m isdsx hpo --n-trials 8
```

Random search over SBPSO/mixing params with train/validation/test split.

## Phase 16 — Profiling / Phase 17 — Memory

```bash
python -m isdsx profile --max-iter 5 --candidate
python -m isdsx memory --candidate
```

## Phase 18 — Scalability

```bash
python -m isdsx scale --fractions 0.25 0.5 0.75 1.0
```

## Phase 20 — Convergence & Phase 15 — Durability

```bash
python -m isdsx convergence --candidate
python -m isdsx durability --repeats 10 --candidate
```

## Batch runner

```bash
python scripts\run_experiments.py --max-iter 30
```

Runs ablation, compare, features, hpo, memory, scale sequentially (restores the
config afterward).