# ISDS-X Module Responsibilities

## Baseline boundary

| Module/package | Responsibility |
|---|---|
| `ISDS/` | Preserved original ISDS implementation. Independent baseline entry points and algorithm behavior remain here. |
| `ISDS_original_backup/` | Archived byte-identical original source. It is not runtime input. |
| `baseline/original_isds/` | Explicit adapter/re-export package for baseline imports. It contains no copied algorithm implementation. |
| `experiments/run_baseline.py` | Baseline-only configuration, split, fit, prediction, metrics, and unique result artifact. |

## Candidate core

| Module/package | Responsibility |
|---|---|
| `isdsx/core/dpminer.py` | Candidate discriminative sequential-pattern mining. |
| `isdsx/core/rule.py` | Rule representation and candidate default fitness. |
| `isdsx/core/sbpso.py` | Candidate set-based particle swarm optimization. |
| `isdsx/core/train.py` | Per-label mining/optimization orchestration. |
| `isdsx/core/objectives.py` | Configurable rule-set fitness terms. |
| `isdsx/core/localsearch.py` | Greedy rule-subset refinement. |
| `isdsx/core/utils.py` | Candidate dataset parsing, splitting, LCS utilities, and prediction. |
| `isdsx/core/GLOBAL_VAR.py` | Candidate/algorithm objective global value. |
| `isdsx/core/configuration.py` | YAML loading and validation. |

## Matching and features

| Module/package | Responsibility |
|---|---|
| `isdsx/matching/ordinary_lcs.py` | Candidate-core ordinary-LCS matcher interface and explanation detail. |
| `isdsx/matching/weighted_lcs.py` | Weighted dynamic-programming similarity and normalized matching evidence. |
| `isdsx/matching/tfidf_weights.py` | Training-only token importance fitting and lookup. |
| `isdsx/matching/interfaces.py` | Optional Protocol contracts for matchers and weight providers. |
| `isdsx/features/representations.py` | Binary/count/TF-IDF token matrices and sequence length features. |

## Models and evaluation

| Module/package | Responsibility |
|---|---|
| `isdsx/models/decision_set.py` | Pure per-class rule matching and prediction. |
| `isdsx/models/showcase.py` | Token/rule feature construction and hybrid Random Forest showcase. |
| `isdsx/evaluation/metrics.py` | Classification and rule-quality metrics. |
| `isdsx/evaluation/reproducibility.py` | Seed, Git, timestamp, and result-record helpers. |

## Data, experiments, and artifacts

| Module/package | Responsibility |
|---|---|
| `isdsx/data/loading.py` | Tab-delimited dataset parsing and deterministic item encoding. |
| `isdsx/data/splitting.py` | Shared stratified Stage 1/Stage 2 split helpers. |
| `isdsx/artifacts/writer.py` | Unique run-directory and JSON writer primitives. |
| `isdsx/experiments/engine.py` | Shared baseline/candidate pipeline engine, provenance, and perturbation support. |
| `isdsx/experiments/stage1.py` | Five-method shared-split comparison. |
| `isdsx/experiments/stage2.py` | Leakage-safe component ablation and repeat/CV workflow. |
| `isdsx/experiment.py` | Final weighted-hybrid holdout workflow. |
| `isdsx/cli.py` | Public command parsing and experiment dispatch. |

## Compatibility shims

The following remain temporarily as import shims rather than implementation owners:

- `ISDS_X/ISDS/*.py` re-export `isdsx.core.*`.
- `isdsx/metrics.py`, `isdsx/reproducibility.py`, `isdsx/config.py`, `isdsx/features.py`.
- `isdsx/showcase.py`, `isdsx/decision_set.py`, `isdsx/weighted_lcs.py`, `isdsx/tfidf_weights.py`.
- `isdsx/engine.py`, `isdsx/stage1.py`, `isdsx/stage2.py`.

A shim may remain until all repository scripts and external import references are migrated. Each shim is covered by direct core or package identity checks where algorithm behavior is involved.

## Dependency direction

```mermaid
flowchart LR
    CLI[CLI and scripts] --> EXP[Experiment runners]
    EXP --> DATA[Data loading/splits]
    EXP --> BASE[Baseline adapter / ISDS]
    EXP --> CORE[ISDS-X core]
    CORE --> MATCH[Ordinary / Weighted matching]
    CORE --> EVAL[Metrics / provenance]
    MODELS[Decision Set / Hybrid RF] --> CORE
    MODELS --> MATCH
    MODELS --> FEATURES
    EXP --> ART[Unique artifact writers]
```

Algorithm modules do not depend on CLI arguments or plotting code. Infrastructure modules should not depend on a particular experiment implementation. Baseline and candidate implementations communicate only through explicit imports or explicit experiment adapters.
