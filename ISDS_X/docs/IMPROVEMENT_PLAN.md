# ISDS-X Improvement Plan

## 1. dpminer.py
- deterministic candidate ordering
- support/coverage caching
- fewer repeated subsequence scans
- explicit candidate ranking
- preserve relative-risk baseline as the default objective

## 2. sbpso.py
- remove module-level global seeding
- local Python/NumPy RNGs
- deterministic ordered rule universe
- fitness memoization
- deterministic tie breaking
- optional early stopping
- optional adaptive mode (disabled by default)

## 3. utils.py
- linear-memory LCS implementation
- keep Hunt–Szymanski implementation available for comparison
- robust dataset parsing
- deterministic prediction tie breaking
- safe empty/zero-denominator handling

## 4. rule.py
- safe MCC calculation
- cached rule-level metrics
- fitness caching
- retain original MCC + complexity objective

## 5. train.py
- deterministic label ordering
- deterministic per-label seeds
- configurable worker count
- ordered parallel aggregation
- explicit SBPSO parameters
- reproducible default: workers=1

## 6. Testing
Add tests for:
- LCS equivalence
- prediction tie breaking
- MCC edge cases
- SBPSO same-seed behavior
- DP miner deterministic ordering
- sequential vs parallel training behavior

## 7. Profiling
Measure:
- pattern mining time
- optimization time
- prediction time
- peak memory where practical
- rule count and average rule length

## 8. Ablation
Evaluate one change at a time:
- baseline
- optimized LCS
- deterministic/cached SBPSO
- optimized mining
- improved prediction tie handling
- combined ISDS-X candidate

Acceptance must consider accuracy, macro F1, MCC, runtime, rule count, and rule complexity.
