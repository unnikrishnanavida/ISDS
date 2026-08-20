# Migration / Safe Adoption

## Do not overwrite the baseline immediately

1. Keep the current `ISDS/` directory as the verified baseline.
2. Copy the candidate files from `drop_in/ISDS/` into a separate Git branch or worktree.
3. Run the existing baseline and the candidate on the same dataset/configuration.
4. Record accuracy, macro F1, MCC, runtime, rule count, and average rule length.
5. Run at least five seeds before accepting a stochastic change.
6. Run an ablation so each improvement is attributable.

## Suggested branch

`experiment/isdsx-core-optimizations`

## Acceptance rule

A change is accepted only when it improves or preserves the primary quality metrics and has an acceptable runtime/memory trade-off. A faster model with lower predictive quality is not automatically better.
