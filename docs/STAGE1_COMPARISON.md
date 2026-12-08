# Stage 1: Shared-Split Comparison

## Result Status

This is a newly generated, single-seed comparison, not a historical result or a multi-seed conclusion. The original implementation was not edited. Machine-readable predictions and provenance are in [`results/comparison/stage1_20261208T062130713350Z.json`](../results/comparison/stage1_20261208T062130713350Z.json); result files are Git-ignored.

## Protocol

- Dataset: `dataset/question.txt`, 1,731 sequences, 3,612 observed tokens, SHA-256 `896a67ef43e79a73f3c7c777a0077f64d89b518876f451b2f77af1a50174afa8`.
- Source snapshot: base commit `b01dd44f5f2b825f501ac42159a1116ef0b6afb7`, working tree dirty; Python 3.13.15, NumPy 2.5.2.
- Seed: 42. A single shared stratified split was used: 1,250 train, 221 validation, and 260 test. Class counts were train 647/603, validation 114/107, and test 135/125 for labels 0/1.
- All methods were fit on the combined 1,471 train-plus-validation rows and evaluated on the same untouched 260 test rows. No threshold or model tuning used the test set. The hybrid used its default 0.50 threshold; no validation threshold search was performed in this comparison.
- Mining parameters: `k=500`, `max_rule=20`; candidate optimizer `max_iter=100`, local seed 42, `workers=1`. The configured `particles=20` is ignored by candidate `fit()`; SBPSO actually initializes a swarm sized to the mined rule count.
- Candidate ordinary, candidate weighted, pure Decision Set, and hybrid variants share the same candidate-trained selected rules. Weighted LCS changes only the candidate prediction scorer and fits IDF weights on the 1,471 development rows.
- “ISDS-X, ordinary LCS” applies the candidate `predict_seq` policy across selected rules. “Pure ISDS-X Decision Set” instead aggregates the best ordinary-LCS score per class. These are deliberately separate classifier policies, not duplicate rows. The hybrid appends binary token, sequence-length, and rule-activation features to a 200-tree Random Forest.

## Results

| Method | Accuracy | Macro F1 | Weighted F1 | MCC | Rules | Train seconds | Inference seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original ISDS | 0.8462 | 0.8452 | 0.8448 | 0.7135 | 20 | 7.0808 | 0.0290 |
| ISDS-X, ordinary LCS | 0.8231 | 0.8196 | 0.8187 | 0.6942 | 17 | 3.0961 | 0.0125 |
| ISDS-X, weighted LCS | 0.8385 | 0.8371 | 0.8365 | 0.7037 | 17 | 3.1200 | 0.0235 |
| Pure ISDS-X Decision Set | 0.7962 | 0.7948 | 0.7942 | 0.6128 | 17 | 3.0961 | 0.0161 |
| ISDS-X Hybrid Random Forest | 0.9500 | 0.9500 | 0.9500 | 0.9002 | 17 | 3.9686 | 0.0154 |

Metrics were independently recomputed from each saved prediction vector against the common ground truth; all five matched. Weighted LCS was 1.54 percentage points above ordinary LCS for this seed and same candidate rules, but one seed is not evidence of a stable improvement. The Decision Set’s lower score reflects its class-wise aggregation policy. The hybrid’s higher score comes from a distinct Random Forest classifier using token and rule features; it is not attributable to Weighted LCS alone.

## Compatibility and Comparability Notes

- Both original and candidate data loaders returned identical rows, labels, and sorted itemsets for this dataset. Their package namespaces were imported explicitly, without `sys.path` switching.
- Original `fit()` uses `ProcessPoolExecutor` unconditionally, hardcodes SBPSO settings/seed behavior, and catches worker exceptions rather than propagating them. This run returned 20 rules and showed no worker error, but its process scheduling and random set iteration limit reproducibility; training time includes process startup.
- Candidate `fit()` supports sequential deterministic execution, but its `particles` argument is currently ineffective. The run records that the swarm size is derived from mined-rule count.
- Original `predict_seq` and candidate `predict_seq` have different tie-breaking behavior. This comparison preserves each implementation’s own prediction policy. The weighted-vs-ordinary candidate rows share candidate tie-breaking and differ only in scorer.
- Existing `compare.py` used an unstratified 80/20 split; existing weighted-LCS records omit Original ISDS and use a different experiment protocol. Neither historical output was reused for this table.
- Training/inference timings are one local run and are descriptive only. No significance, multi-seed stability, robustness, or generalization claim is made here.

## Next Gate

Stage 1 is complete for seed 42. Before Stage 2, the comparison should be repeated across predeclared seeds, with original worker errors and nondeterminism reported. Ablations, cross-validation, robustness, profiling, and graphs remain future stages and are not represented by this report.