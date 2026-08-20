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