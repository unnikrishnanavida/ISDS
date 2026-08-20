# Abstract Alignment Audit

**Date**: 2026-08-20
**Branch**: feature/weighted-lcs-abstract-alignment
**Frozen reference**: commit `44dd9e1` — hybrid showcase final holdout acc **96.54%**

## Requirement vs current implementation

| Abstract requirement | Current implementation | Where | Status |
|---|---|---|---|
| Sequence Classification | Full pipeline classifies token sequences | `isdsx/showcase.py`, `ISDS_X/ISDS/` | ✅ |
| Decision Set | Per-class rule sets form an interpretable decision set | `ISDS_X/ISDS/dpminer.py` (Rules per class) | ✅ |
| LCS | Ordinary unweighted LCS (match-count) | `ISDS_X/ISDS/utils.py` `LCS()` | ✅ |
| **Weighted LCS** | **NOT implemented** — no token-importance weights in DP | — | ❌ |
| TF-IDF | TF-IDF vectorizer used ONLY as a token representation experiment | `isdsx/features.py` `tfidf_matrix()` | ⚠️ not wired into LCS |
| Explainable AI | `isdsx/explain.py` explains rule-level score per prediction | `isdsx/explain.py` | ✅ (uses ordinary LCS) |
| Sequential patterns | DPMinier mines subsequence patterns per class | `ISDS_X/ISDS/dpminer.py` | ✅ |
| Rule optimization | SBPSO optimizes rule subsets | `ISDS_X/ISDS/sbpso.py` + `objectives.py` | ✅ |

## The gap (proving where TF-IDF must enter LCS)

Current LCS (in `ISDS_X/ISDS/utils.py`):
```python
def _lcs_length_linear(seq, pattern):
    # counts MATCHES, each match contributes +1 regardless of token importance
    ...
def LCS(seq, pattern, precision, max_score):
    length = _lcs_length_linear(seq, pattern)
    return precision * length / len(pattern)
```

**No TF-IDF anywhere in this path.** Every matching token contributes equally.

## Required change

1. Compute TF-IDF token → weight map **on training data only**.
2. Modify LCS DP so each matched token contributes its **weight** instead of +1.
3. Normalize: divide by the pattern's total weight (sequence of perfect matches = 1.0).
4. Route `predict_seq`, the hybrid rule-activation features, SBPSO fitness, and
   `explain.py` through the SAME weighted scorer.
5. Keep the ordinary scorer available for the ablation study (Phase 13) and for
   the frozen-reference comparison.

## Files to create / modify

- NEW `isdsx/tfidf_weights.py` — train-only TF-IDF weight map.
- NEW `isdsx/weighted_lcs.py` — weighted LCS with normalization + evidence.
- MODIFY `isdsx/showcase.py` — rule activation uses weighted LCS (configurable).
- MODIFY `isdsx/explain.py` — expose weights, matched tokens, normalized score.
- NEW `tests/test_weighted_lcs.py` — 10+ targeted tests.
- NEW experiments: ablation (ordinary vs weighted), CV, multi-seed, holdout.
- MODIFY `isdsx/experiment.py` — final command emits `tfidf_weights.json`,
  `weighted_lcs_results.json`.

## Integrity rules

- TF-IDF fitted ONLY on training; never on test.
- Training and inference use the SAME scorer (SBPSO must optimize what predicts).
- The 96.54% hybrid remains the reference; weighted-LCS result reported honestly
  whether it improves, matches, or decreases.