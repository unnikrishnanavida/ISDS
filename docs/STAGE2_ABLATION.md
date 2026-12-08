# Stage 2: Component Ablation and Algorithm Verification

## Status and Provenance

This is a new repeated-CV experiment, not a reuse of Stage 1 or historical outputs. The original `ISDS/` source tree was not modified. Full machine-readable results, fold confusion matrices, optimization traces, and repeat-level predictions are in [`stage2_results.json`](../results/ablation/stage2/20261208T075506321047Z/stage2_results.json) and [`per_example_predictions.json`](../results/ablation/stage2/20261208T075506321047Z/per_example_predictions.json). These result files are Git-ignored.

The run used base commit `b01dd44f5f2b825f501ac42159a1116ef0b6afb7` with a dirty working tree. Consult the JSON metadata for package versions, exact config, and run source state. The dataset was `dataset/question.txt`, SHA-256 `896a67ef43e79a73f3c7c777a0077f64d89b518876f451b2f77af1a50174afa8`.

## Algorithm Audit

- **DPMiner:** mines class-specific subsequences, ranks by relative risk, and removes covered positive rows (sequential covering). Candidate support caching and deterministic ordering are active. Its `while len(_results) <= max_rule` condition can yield `max_rule + 1`; actual counts are recorded and the cap behavior remains an audit item.
- **Rule generation:** each rule stores training positive/negative coverage and derives precision, recall, specificity, and MCC. Training precision is 1.0 across these folds, so it is not evidence of held-out relevance; test-fold rule precision is reported separately.
- **SBPSO:** initializes exactly `particles_num` non-empty subsets from its local Python RNG and uses a local NumPy generator for velocity coefficients. Updates include personal/social differences, tournament additions, and removals; personal/global bests are retained separately. Default stopping is `max_iter`; configured patience stops earlier, and adaptive mode enables diversification. Per-fold best-fitness histories are saved.
- **SBPSO configuration defect:** confirmed and fixed before this run. Candidate `fit()` previously dispatched `len(rules)` instead of `particles`; `fit_ex()` did the same and exposed no particle option. Both now pass configured `particles` (20 in this run). Regression tests verify the count reaches SBPSO. The original implementation remains unchanged and continues to size its swarm from rule count.
- **Objectives:** default candidate fitness is MCC plus rule-count/length terms. The pre-existing enhanced objective was used without test-set tuning: `alpha=1`, `beta=0.3`, `gamma=0.1`, `lambda_c=0.33`, `mu=0.05`. Objective-weight forwarding was fixed earlier; K changes fitness while keeping SBPSO enabled.
- **Local search:** bit-flip hill climbing accepts strict fitness improvements, tries removals before additions, and is bounded by `max_rounds`. The `fit_ex()` gate that previously skipped local search for the default objective was fixed. C compares the same candidate default objective and optimizer with/without this search.
- **TF-IDF and Weighted LCS:** token-vectorizer TF-IDF (G) and token-level IDF weights for rule matching (E) are distinct factors. Both are fit within each training fold only. E uses B's exact candidate rules and changes only the inference scorer; the optimizer is not retrained against weighted scores in this contrast.
- **Decision Set:** H aggregates the best ordinary-LCS score per class. It is not the same prediction policy as the candidate global `predict_seq`; this semantic distinction is kept explicit.
- **Hybrid Random Forest:** F/G use token features plus sequence-length statistics without rule activations. J uses binary token features, length statistics, and per-class rule best-score/fire-count features. All transforms and feature selection are fitted inside each training fold. RF uses 200 trees and its fixed default decision threshold; no threshold tuning was performed.

## Experimental Design

- Five repeated stratified five-fold evaluations, repeat seeds 42–46. Each repeat evaluates all 1,471 Stage 1 development rows exactly once out-of-fold. The Stage 1 final holdout indices (260 rows) are excluded from every training and evaluation fold.
- Split indices derive from the frozen Stage 1 1,250/221/260 split; Stage 1 train and validation rows form the Stage 2 development pool. No prediction, threshold, feature-selection, TF-IDF, or model-selection decision used the final holdout.
- Per repeat, each method has 1,471 out-of-fold predictions. The artifact has 7,355 per-example records across the five repeats and 25 fold records. All fold metrics were recomputed from saved predictions and matched.
- RF threshold remained 0.50; therefore no validation-threshold selection was needed. A, B, C, E, H, K, and L use the same global label set. D aliases B (same ordinary-LCS method); I aliases F (binary-token RF without rule features), avoiding redundant fits.
- Results below are mean ± sample standard deviation over the five repeat-level out-of-fold evaluations, not 25 independent fold observations. Paired Wilcoxon signed-rank tests use the five repeat-level scores. These tests are low-power at n=5.
- Timings are local measurements and include each method's declared work. `tracemalloc` reports peak Python allocations only; it excludes native NumPy/scikit-learn allocations and child-process memory, so memory values are lower bounds and not comparable as total resident memory.

## Predictive Metrics

| Method | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | MCC | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| A Original ISDS | 0.8509 ± 0.0143 | 0.8543 ± 0.0170 | 0.8524 ± 0.0151 | 0.8507 ± 0.0142 | 0.8507 ± 0.0141 | 0.7067 ± 0.0321 | 0.8524 ± 0.0151 |
| B ISDS-X, no local search | 0.8654 ± 0.0069 | 0.8889 ± 0.0043 | 0.8697 ± 0.0066 | 0.8642 ± 0.0071 | 0.8637 ± 0.0072 | 0.7584 ± 0.0110 | 0.8697 ± 0.0066 |
| C ISDS-X, local search | 0.8571 ± 0.0048 | 0.8827 ± 0.0034 | 0.8617 ± 0.0046 | 0.8556 ± 0.0049 | 0.8551 ± 0.0050 | 0.7441 ± 0.0081 | 0.8617 ± 0.0046 |
| D Ordinary LCS | Same as B | Same as B | Same as B | Same as B | Same as B | Same as B | Same as B |
| E Weighted LCS | 0.8774 ± 0.0090 | 0.8937 ± 0.0060 | 0.8810 ± 0.0087 | 0.8767 ± 0.0092 | 0.8764 ± 0.0093 | 0.7746 ± 0.0147 | 0.8810 ± 0.0087 |
| F Binary-token RF, no rules | 0.9520 ± 0.0036 | 0.9525 ± 0.0036 | 0.9529 ± 0.0036 | 0.9520 ± 0.0036 | 0.9520 ± 0.0036 | 0.9054 ± 0.0071 | 0.9529 ± 0.0036 |
| G TF-IDF-token RF, no rules | 0.9407 ± 0.0037 | 0.9415 ± 0.0038 | 0.9417 ± 0.0038 | 0.9407 ± 0.0037 | 0.9407 ± 0.0037 | 0.8831 ± 0.0075 | 0.9417 ± 0.0038 |
| H Pure Decision Set | 0.8460 ± 0.0098 | 0.8510 ± 0.0148 | 0.8473 ± 0.0116 | 0.8456 ± 0.0098 | 0.8456 ± 0.0096 | 0.6983 ± 0.0262 | 0.8473 ± 0.0116 |
| I RF without rule activations | Same as F | Same as F | Same as F | Same as F | Same as F | Same as F | Same as F |
| J Binary-token RF + rule activations | 0.9458 ± 0.0034 | 0.9459 ± 0.0034 | 0.9464 ± 0.0034 | 0.9457 ± 0.0034 | 0.9458 ± 0.0035 | 0.8923 ± 0.0067 | 0.9464 ± 0.0034 |
| K Enhanced objective + SBPSO | 0.8768 ± 0.0062 | 0.8942 ± 0.0050 | 0.8805 ± 0.0059 | 0.8761 ± 0.0064 | 0.8757 ± 0.0064 | 0.7746 ± 0.0103 | 0.8805 ± 0.0059 |
| L DPMiner without SBPSO | 0.9131 ± 0.0050 | 0.9131 ± 0.0050 | 0.9132 ± 0.0052 | 0.9130 ± 0.0050 | 0.9131 ± 0.0050 | 0.8263 ± 0.0102 | 0.9132 ± 0.0052 |

## Rules and Computational Cost

| Method | Rules | Test rule coverage | Mean test rule precision | Duplicate rules | Same-label activation Jaccard | Train seconds/fold | Inference seconds/fold | Peak Python MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A Original ISDS | 18.96 ± 1.74 | 0.6630 ± 0.0410 | 0.9793 ± 0.0184 | 0 | 0.0036 ± 0.0029 | 9.75 ± 2.33 | 0.0510 ± 0.0156 | 0.71 ± 0.00 |
| B ISDS-X, no local search | 17.68 ± 1.11 | 0.6570 ± 0.0381 | 0.9801 ± 0.0192 | 0 | 0.0031 ± 0.0023 | 35.76 ± 14.93 | 0.0407 ± 0.0337 | 11.19 ± 0.36 |
| C ISDS-X, local search | 14.64 ± 0.36 | 0.6381 ± 0.0366 | 0.9757 ± 0.0236 | 0 | 0.0028 ± 0.0018 | 34.00 ± 14.98 | 0.0277 ± 0.0094 | 12.54 ± 0.30 |
| E Weighted LCS | 17.68 ± 1.11 | 0.6570 ± 0.0381 | 0.9801 ± 0.0192 | 0 | 0.0031 ± 0.0023 | 35.88 ± 14.97 | 0.0582 ± 0.0320 | 12.09 ± 0.38 |
| F Binary-token RF, no rules | N/A | N/A | N/A | N/A | N/A | 5.43 ± 2.73 | 0.0610 ± 0.0368 | 11.68 ± 0.03 |
| G TF-IDF-token RF, no rules | N/A | N/A | N/A | N/A | N/A | 4.83 ± 2.34 | 0.0458 ± 0.0282 | 11.71 ± 0.00 |
| H Pure Decision Set | 17.68 ± 1.11 | 0.6570 ± 0.0381 | 0.9801 ± 0.0192 | 0 | 0.0031 ± 0.0023 | 35.76 ± 14.93 | 0.0374 ± 0.0195 | 11.19 ± 0.36 |
| J RF + rule activations | 17.68 ± 1.11 | 0.6570 ± 0.0381 | 0.9801 ± 0.0192 | 0 | 0.0031 ± 0.0023 | 42.33 ± 17.77 | 0.0624 ± 0.0409 | 12.23 ± 0.23 |
| K Enhanced objective | 23.68 ± 0.44 | 0.7025 ± 0.0322 | 0.9802 ± 0.0174 | 0 | 0.0049 ± 0.0026 | 34.21 ± 16.24 | 0.0532 ± 0.0208 | 12.07 ± 0.32 |
| L No SBPSO | 42.00 ± 0.00 | 0.7776 ± 0.0232 | 0.9702 ± 0.0151 | 0 | 0.0065 ± 0.0016 | 26.17 ± 13.56 | 0.0850 ± 0.0518 | 10.81 ± 0.45 |

Training rule precision was 1.0 for every rule-based method in every fold, a consequence of sequential covering and not a held-out result. Test rule precision above is computed per rule on its activated test examples; examples not covered by any rule are excluded from that per-rule precision denominator. Test rule coverage is the union of rule activations over test examples. No duplicate same-label patterns were observed. Same-label Jaccard overlap is an activation-overlap proxy, not a human interpretability score.

## Paired Tests and Interpretation

| Paired comparison (left minus right) | Accuracy p | Macro-F1 p | MCC p | Mean accuracy difference |
|---|---:|---:|---:|---:|
| A Original vs B candidate | 0.1875 | 0.3125 | 0.0625 | -0.0145 |
| B no local search vs C local search | 0.1875 | 0.1875 | 0.1875 | +0.0083 |
| D ordinary LCS vs E weighted LCS | 0.0625 | 0.0625 | 0.0625 | -0.0120 |
| F binary tokens vs G TF-IDF tokens | 0.0625 | 0.0625 | 0.0625 | +0.0113 |
| I no rule features vs J rule features | 0.0625 | 0.0625 | 0.0625 | +0.0063 |
| B default objective vs K enhanced objective | 0.1250 | 0.1250 | 0.1875 | -0.0114 |
| B with SBPSO vs L no SBPSO | 0.0625 | 0.0625 | 0.0625 | -0.0477 |

For rows whose name starts “vs”, a negative mean left-minus-right difference means the right-hand method had higher accuracy. All exact two-sided Wilcoxon p-values are at least 0.0625; none meets 0.05. With only five paired repeats these tests have low power and do not establish equivalence or significance.

### Findings

1. **Original versus candidate rule core:** B averages 86.54% accuracy versus 85.08% for original ISDS, but the paired test does not support a reliable improvement (p=0.1875 for accuracy). The candidate core therefore does not demonstrate a statistically supported performance gain here.
2. **Weighted LCS:** E is 1.20 percentage points above D/B on mean accuracy and 1.25 points on macro F1 for the paired repeats, with p=0.0625. It changes about 2.09% of predictions on average but leaves rules, coverage, precision, and redundancy identical because it reuses B's rule set. This is a promising directional result, not a confirmed improvement; a larger independent-seed study is needed.
3. **Local search:** C reduces the selected set from 17.68 to 14.64 rules and slightly lowers activation overlap, but mean accuracy falls 0.83 points, test coverage falls 1.89 points, and test rule precision falls about 0.44 points. No paired test is significant. This is a compactness/runtime trade-off, not an accuracy gain.
4. **Enhanced objective:** K is directionally 1.14 points above B in accuracy, with higher rule count (23.68 vs 17.68) and coverage (0.703 vs 0.657); its paired accuracy p=0.125. The configured objective did not establish a reliable benefit and appears to favor coverage at the cost of a larger set.
5. **SBPSO:** Removing SBPSO yields 91.31% accuracy and 42 rules versus 86.54% and 17.68 rules with SBPSO. The no-SBPSO rules cover more rows, but test rule precision is lower, same-label overlap is higher, inference is slower, and the set is much larger. SBPSO therefore improves compactness and inference cost in this comparison, while reducing coverage and measured predictive accuracy; the accuracy difference is not significant at five repeats.
6. **Token TF-IDF:** G is 1.13 percentage points below binary token features F (paired p=0.0625). TF-IDF was leakage-safe but showed no benefit on this dataset/protocol.
7. **Rule-activation RF features:** J is 0.63 points below F (paired p=0.0625) and increases mean training cost from 5.43 to 42.33 seconds/fold because rule mining/training is included. This experiment provides no predictive benefit from the added rule features; it does not assess their human explanation utility.
8. **Pure Decision Set and explanations:** H reaches 84.60%, close to the rule-only methods. Explanations with activated patterns are retained per fold, but this study did not include a human relevance or fidelity evaluation. Weighted LCS changes scoring; it did not improve rule precision, coverage, or redundancy in this controlled contrast.
9. **Hybrid RF:** Binary-token RF without rules is the strongest tested accuracy (95.20%); it is not an ISDS-X rule learner. J reaches 94.58%. These values must not be attributed to Weighted LCS or the Decision Set alone.

## Charts and Reproduction

- [Accuracy by component](../results/ablation/stage2/20261208T075506321047Z/performance_accuracy.png)
- [Macro F1 by component](../results/ablation/stage2/20261208T075506321047Z/performance_macro_f1.png)
- [Training cost](../results/ablation/stage2/20261208T075506321047Z/training_cost.png)

Run the same design with:

```powershell
python -m isdsx stage2 --config configs/final.yaml --seeds 42 43 44 45 46 --folds 5
```

The Stage 2 suite and related regressions passed **45 tests**. The original `ISDS/` package remains unchanged. Stage 1's held-out artifact and historical result files were not modified.