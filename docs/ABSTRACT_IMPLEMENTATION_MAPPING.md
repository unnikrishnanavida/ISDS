# Abstract → Implementation Mapping

Every claim in the submitted abstract must have code, tests, experiments, and
documentation behind it. This table is the traceability record.

| Abstract claim | Source-code implementation | Test | Experimental evidence | Documentation |
|---|---|---|---|---|
| Sequence Classification | `isdsx/showcase.py` + `isdsx/decision_set.py` classify token sequences | `tests/test_showcase.py` | CV/holdout in `results/weighted_lcs/` | docs/SHOWCASE.md |
| Decision Set | `isdsx/decision_set.py` (per-class rules, class-wise aggregation) | `test_showcase` + weighted tests | `A/B_*_ds` variants in `weighted_lcs_results.json` | docs/ARCHITECTURE.md |
| TF-IDF | `isdsx/tfidf_weights.py` (TfidfWeights, train-only fit) | `test_weighted_lcs.py::test_tfidf_weights_are_train_fit_and_finite` | `results/final/tfidf_weights.json` top tokens | docs/METHODOLOGY.md §Weighted LCS |
| **Weighted LCS** | `isdsx/weighted_lcs.py` (weighted DP, normalized) | 11 tests incl. `test_high_tfidf_token_contributes_more`, `test_order_is_respected`, `test_normalized_range` | `B_weighted_ds` beats `A_plain_ds` (+4.6 pts holdout) | docs/METHODOLOGY.md §Weighted LCS |
| Importance Weights | `TfidfWeights.token_weights()` — common→low, discriminative→high | tfidf tests | `results/final/tfidf_weights.json` | docs/METHODOLOGY.md |
| Rule scoring uses weights | `rule_activation_features(..., matcher=WeightedLCS)` + `DecisionSet(matcher=...)` | weighted-lcs + decision-set tests | `D_weighted_hybrid` ≥ C_plain in CV & holdout | docs/ARCHITECTURE.md |
| Explainable AI | `DecisionSet.explain()` exposes matched tokens, weights, weighted score, winning class | `test_decision_set` integration | `results/final/explain_example.json` | docs/SHOWCASE.md, docs/API.md |

## Where TF-IDF enters LCS (proof)

1. `TfidfWeights.fit(train)` → `{token: normalized_idf}`.
2. `WeightedLCS.__init__(token_weights)` stores that map.
3. `WeightedLCS._dp(seq, pattern)` DP recurrence:
   `dp[i][j] = dp[i-1][j-1] + self.weight_of(seq[i-1])` when tokens match —
   each **matched token contributes its TF-IDF weight** instead of +1.
4. `WeightedLCS.score` normalizes by `pattern_weight` (sum of the pattern's
   token weights) → bounded [0, 1].
5. `rule_activation_features(docs, rules, label_set, matcher)` and
   `DecisionSet(matcher)` route rule matching through this scorer.
6. `isdsx/experiment.py` builds the matcher on **dev (train+val) only** and uses
   it for the final holdout — no test leakage, training and inference agree.

## Integrity

- TF-IDF vocabulary/weights: fit on training only (Phase 12).
- Feature selection: fit on training folds only.
- Rule mining & SBPSO: training data only.
- Threshold/hyperparameters: validation only.
- Final test: touched once, at the end.