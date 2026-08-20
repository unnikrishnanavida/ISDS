# Upgrade Pack Status

## Implemented in this pack

- Core candidate replacements for the five high-impact files.
- Deterministic-capable SBPSO.
- Linear-memory LCS.
- Support/coverage caching in pattern mining.
- Safe MCC/rule metrics.
- Deterministic training aggregation and per-label seeds.
- Core unit tests.
- Profiling runner.
- Multi-seed execution runner.
- Robustness execution runner.
- Controlled ablation plan.

## Verified here

- 5 core tests pass in the isolated pack.
- A synthetic end-to-end smoke test reaches 1.0 accuracy on the toy data.

## Not claimed

- No claim of >90% accuracy on the real `question.txt` dataset.
- No claim that every optimization improves the real dataset.
- No real-dataset multi-seed/ablation result is being fabricated.

The real dataset experiments must be run in the user's Windows environment with the project's dependencies and measured against the frozen baseline.
