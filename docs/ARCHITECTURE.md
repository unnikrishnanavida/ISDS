# ARCHITECTURE

## Data flow

```
dataset/question.txt
        │  (label<TAB>tokens per line)
        ▼
isdsx.engine.load_encoded()          → encoded sequences + labels + itemset
        │
        ▼
train_test_split (or StratifiedKFold)
        │
        ▼
ISDS_X.train.fit_ex() / ISDS.train.fit()
   ├─ DPMinier.run(k, max_rule)      → top-k discriminative sequential patterns
   │     (deterministic DFS order, support/coverage cache)
   ├─ SBPSO(...).run()               → subset of mined rules (g-best selection)
   │     (local RNG, fitness cache, optional adaptive coefficients + diversity,
   │      optional local-search refinement)
   └─ returns selected Rule objects
        │
        ▼
predict_seq(seq, rules, labels)      → label + match type
        │
        ▼
isdsx.metrics.binary_classification_metrics()  → accuracy/F1/MCC/specificity/...
        │
        ▼
results/<experiment>/*.json
```

## Module map (isdsx package)

| Module | Responsibility |
|---|---|
| `engine.py` | shared pipeline: load → split → fit → predict → metrics (both ISDS/ISDS-X) |
| `metrics.py` | classification + rule-quality metrics, mean/std/CI summaries |
| `cli.py` / `__main__.py` | `python -m isdsx <command>` |
| `ablation.py` | Phase 11 controlled variants A–E |
| `compare.py` | Phase 19 conventional-model benchmarks |
| `featureselection.py` | Phase 8 token-level mutual-information filtering |
| `featureselection_cli.py` | feature-selection experiment runner |
| `hpo.py` | Phase 10 randomized hyper-parameter search with honest test evaluation |
| `memory.py` | Phase 17 tracemalloc peak-memory measurement |
| `profiling.py` | Phase 16 cProfile runner |
| `scalability.py` | Phase 18 dataset-fraction scalability |
| `convergence.py` (in cli) | Phase 20 per-iteration gbest curves |
| `durability.py` (in cli) | Phase 15 repeated-run crash/degredation monitor |
| `statistics.py` | Phase 30 paired t-test / Wilcoxon / bootstrap / Cohen's d |
| `statistics_cli.py` | statistical comparison command |
| `explain.py` | Phase 22 per-prediction rule evidence |
| `api.py` | Phase 27 HTTP API + Phase 28 dashboard |
| `tfidf_weights.py` | Abstract alignment: TF-IDF token importance (train-only fit) |
| `weighted_lcs.py` | Abstract alignment: normalized TF-IDF Weighted LCS scorer |
| `decision_set.py` | Abstract alignment: interpretable rule-only decision-set classifier |
| `weighted_fitness.py` | Abstract alignment: SBPSO fitness using the same matcher |

## Weighted-LCS pipeline (abstract alignment)

```
dataset
  → train/val/test split (test untouched)
  → TfidfWeights.fit(train)          → token → weight map (train only)
  → DPMinier mines per-class rules (train only)
  → WeightedLCS(token_weights)       → weighted DP scorer
  → DecisionSet(rules, matcher)      → class-wise best weighted rule score → prediction
        (pure interpretable decision set)
  → hybrid: rule_activation_features(..., matcher) + token features → RandomForest
  → explain: matched tokens + TF-IDF weights + weighted score + winning class
```

## Candidate-package additions (ISDS_X/ISDS)

| File | Purpose |
|---|---|
| `objectives.py` | Phase 7 configurable multi-objective fitness (MCC/coverage/confidence/…/redundancy) |
| `localsearch.py` | Phase 9 rule-set refinement hill-climber |
| `sbpso.py` | Phase 6 adaptive coefficients + stagnation diversity (deterministic-capable) |
| `train.py` | `fit_ex()` wiring objective/adaptive/local-search (original `fit` preserved) |

## Migrated Stage 5 structure

- `ISDS/` remains the preserved original baseline package.
- `baseline/original_isds/` is an explicit adapter/re-export package; it does not copy algorithm source.
- `isdsx/core/` owns the candidate DPMiner, Rule, SBPSO, Train, Objective, LocalSearch, and candidate Utils implementations.
- `isdsx/matching/` owns ordinary/weighted matching and TF-IDF weight providers.
- `isdsx/features/`, `isdsx/models/`, `isdsx/evaluation/`, `isdsx/data/`, `isdsx/experiments/`, and `isdsx/artifacts/` separate feature generation, classification, metrics, provenance, split/data handling, runners, and persistence.
- Candidate selection uses explicit imports rather than `sys.path` or `sys.modules` mutation.
- Compatibility shims remain under `ISDS_X/ISDS/` and legacy `isdsx/*.py` paths while external scripts/tests are migrated.
- Every experiment shares the evaluation metrics and unique artifact conventions.

```mermaid
flowchart LR
    CLI[CLI and scripts] --> EXP[Experiment runners]
    EXP --> DATA[Data and splits]
    EXP --> BASE[Original ISDS baseline]
    EXP --> CORE[ISDS-X core]
    CORE --> MATCH[Ordinary / Weighted matching]
    CORE --> METRICS[Shared evaluation metrics]
    MODELS[Decision Set / Random Forest] --> CORE
    MODELS --> MATCH
    EXP --> ART[Unique JSON run artifacts]
```