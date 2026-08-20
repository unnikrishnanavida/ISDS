# METHODOLOGY

## 1. ISDS (baseline algorithm)

For each class label:
1. **DPMinier** mines the top-k **discriminative sequential patterns** separating
   the label's sequences from all others (support-based prefix DFS + relative-risk
   ranking). Selected patterns become `Rule` objects with positive/negative covers.
2. **SBPSO** (set-based PSO) searches the rule subset that maximizes
   `fitness = MCC + λ·(size_term + len_term)` — a trade-off of predictive power,
   compactness, and rule length.
3. Classification scores every rule by LCS-based similarity to the test sequence
   and picks the highest scoring rule's label.

## 2. Deficiencies identified in the baseline

| # | Problem | Consequence |
|---|---|---|
| D1 | module-level `random.seed(42)` + `ProcessPoolExecutor` | run-to-run nondeterminism (±3% accuracy) |
| D2 | g-best update `if idx > 0` skips particle 0 | suboptimal g-best |
| D3 | `p_bests` aliases particle sets | mutation corrupts personal-best memory |
| D4 | `m*n` LCS matrix per prediction | avoidable memory |
| D5 | set/dict iteration order (hash seed) | unstable pattern selection / ties |
| D6 | rule fitness ignores coverage/confidence/redundancy | solutions can be brittle/duplicated |

## 3. ISDS-X modifications (each independently justified)

### Determinism (fixes D1, D2, D3, D5)
- local `random.Random` / `np.random.default_rng` seeded per label; `workers=1`
  default; ordered universe; sorted tie-breaking; g-best & p-best fixes.

### DP mining efficiency (D4)
- `_cover`/`_support` cache `(pattern, db)` → removes repeated `is_subseq` scans;
- deterministic DFS ordering by `(-support, item)` for stable pattern ranking.

### Prediction & utilities
- linear-memory LCS (O(min(m,n)) aux space, same recurrence);
- deterministic prediction ties;
- robust parsing and safe zero-denominator metrics (MCC, precision).

### Multi-objective fitness (Phase 7)
`fitness = α·MCC + β·coverage + γ·confidence − λ·complexity − μ·redundancy`
with defaults collapsing to the original objective. Optional, off by default.

### Adaptive SBPSO (Phase 6)
- exploration-first → exploitation-later coefficient schedule
  (`c1` decays, `c2` grows, `c3` decays, `c4` grows over iterations);
- stagnation detection with diversity restart.

### Local search hybrid (Phase 9)
- post-optimization hill climb on rule membership (add/remove best-first).

## 4. Evaluation protocol

- Same dataset split logic and metrics for every comparison.
- Multi-seed (Phase 12), 5-fold CV (Phase 13), noise robustness (Phase 14),
  durability (Phase 15), scalability (Phase 18), and statistical paired tests
  (Phase 30) as documented in `RESULTS.md`.
- No test-set manipulation; no accuracy chasing.

---

## 5. TF-IDF Weighted LCS (abstract alignment)

### What TF-IDF is
TF-IDF (term frequency–inverse document frequency) measures how distinctive a
token is across a corpus. A token that appears in many sequences (e.g. a common
stop-like symbol) has **low** weight; a token confined to few sequences of one
class is **discriminative** and gets a **high** weight.

### Why it is needed
ISDS-X's rules are sequences of tokens. Ordinary LCS counts every matching
token equally, so a rule matching one highly-informative token and a rule
matching several generic tokens score alike. Weighting tokens by importance lets
the matcher "listen" to the discriminative tokens.

### What ordinary LCS is
Longest Common Subsequence — the length of the longest subsequence common to two
sequences, preserving order. It underpins ``predict_seq`` rule scoring.

### Problem with ordinary LCS
All tokens contribute ``+1`` regardless of discriminative value, so common
tokens can dominate a match even when the informative structure is absent.

### What Weighted LCS changes
``WeightedLCS`` sums each matched token's **TF-IDF weight** inside the DP:
```
dp[i][j] = dp[i-1][j-1] + w(seq[i])   when seq[i]==pattern[j]
         = max(dp[i-1][j], dp[i][j-1]) otherwise
```
A matched high-IDF token contributes much more than a common token.

### Normalization
`normalized = matched_weight / sum(pattern token weights)`
- identical/perfect subsequence → 1.0
- no overlap → 0.0
- bounded to [0,1]; no NaN.

### How weights are calculated
`isdsx/tfidf_weights.py` fits `TfidfVectorizer` on **training only**, normalises
IDF by the max IDF, and exposes a token→weight map.

### How rules use the score
`rule_activation_features(..., matcher=WeightedLCS)` in `isdsx/showcase.py` and
`DecisionSet(matcher)` in `isdsx/decision_set.py` route rule scoring through
Weighted LCS — each rule's activated tokens are matched with their weights.

### How SBPSO optimizes the rules
`isdsx/weighted_fitness.py` builds the SBPSO fitness on the same matcher, so the
optimiser optimizes the **same scoring** as prediction (no train/inference gap).

### How the final prediction is made
For the pure decision set, the winning class is the label whose rules reach the
highest best weighted score. In the hybrid, weighted rule-activation features
are concatenated to token features and classified by RandomForest.

### How it is explained
`DecisionSet.explain()` returns, per rule, the matched tokens, their TF-IDF
weights, the raw matched weight, and the normalized weighted-LCS score, plus the
winning class — e.g. `results/final/explain_example.json`.