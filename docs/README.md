# ISDS → ISDS-X

Final-year project: transforming the **ISDS** (interpretable sequence classification
via discriminative pattern mining + set-based particle swarm optimization) baseline into a
reproducible, robust, high-performance research implementation.

## Repository layout

```
ISDS/                    original baseline (NEVER modified)
ISDS_original_backup/    frozen backup of the original core files
ISDS_X/                  experimental / improved candidate package
  ├─ ISDS/               candidate replacements (dpminer, sbpso, rule, train, utils)
  ├─ tests/              candidate unit tests
  ├─ experiments/        ISDS-X experiment runners
  └─ docs/               improvement plan + per-file audit
isdsx/                   shared experiment engine, CLI, API, metrics
configs/                 YAML configurations
experiments/             baseline runner
docs/                    final documentation
results/                 all measured experiment records (git-ignored)
scripts/                 standalone helper runners
tests/                   infrastructure + ISDS-X utility tests
```

## Quick start

```bash
python -m pip install -r requirements.txt

# Original baseline (reproducible first-run only; see REPRODUCIBILITY)
python experiments/run_baseline.py

# ISDS-X candidate evaluation
python -m isdsx eval --candidate

# Multi-seed comparison
python -m isdsx multiseed            --seeds 42 43 44 45 46 47 48 49
python -m isdsx multiseed --candidate --seeds 42 43 44 45 46 47 48 49

# Statistical comparison of the two
python -m isdsx stats --metric accuracy

# 5-fold cross validation, robustness, ablation, convergence, etc.
python -m isdsx crossval --folds 5 --candidate
python -m isdsx robustness --candidate
python -m isdsx ablation
python -m isdsx convergence --candidate

# Profiling / memory / scalability
python -m isdsx profile --max-iter 5 --candidate
python -m isdsx memory --candidate
python -m isdsx scale --fractions 0.25 0.5 0.75 1.0 --candidate

# API + interactive dashboard
python -m isdsx.api            # then open http://127.0.0.1:8000/static
```

## Key results (see docs/RESULTS.md)

- ISDS-X is **bit-identical across runs** (deterministic by default, workers=1).
- Statistically **no loss of predictive quality** vs the original (paired t-test p≈0.82),
  while being **~2.3× faster** and with more stable CV variance.
- The sequential-rule learner (ISDS/ISDS-X) does not push >90% on `question.txt`
  (82–91% band); that is the learner's genuine ceiling on this data. Conventional
  bag-of-token models (Decision Tree 96%, Random Forest 95%) do exceed it in
  raw accuracy but are not interpretable sequential-pattern-rule models. The
  project's value is reproducibility, robustness, speed, and interpretability.

## Documentation

- `docs/RESULTS.md` — measured evidence.
- `docs/REPRODUCIBILITY.md` — determinism analysis and how to reproduce.
- `docs/METHODOLOGY.md` — algorithms and modifications, with rationale.
- `docs/ARCHITECTURE.md` — module map and data flow.
- `docs/EXPERIMENTS.md` — how to run every phase.
- `docs/API.md` — API + dashboard usage.
- `ISDS_X/docs/FILE_AUDIT.md` — per-change audit of every candidate file vs original.
- `ISDS_X/docs/IMPROVEMENT_PLAN.md` — improvement plan with acceptance rules.