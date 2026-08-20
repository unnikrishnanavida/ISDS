# ISDS vs ISDS-X — Core File Audit (Phase 4)

**Date**: 2026-08-20
**Environment**: Python 3.13.15 (Windows amd64) · numpy 2.5.2 · scikit-learn 1.9.0 ·
extratools 0.8.2.1 · tqdm 4.70.0 · PyYAML 6.0.3 · pytest 9.1.1
**Git baseline**: `3ae25e7` ("chore: establish original ISDS baseline") — original algorithm untouched
**Dataset**: `dataset/question.txt` (1,731 samples, 2 classes, test_size=0.2, seed=42)

---

## 1. Method

1. Hash-compared `ISDS/*.py` against `ISDS_original_backup/*.py` → **6/6 IDENTICAL** (original is
   protected; `git diff HEAD -- ISDS` produces zero output).
2. Read both versions of every core file: `dpminer.py`, `sbpso.py`, `utils.py`, `rule.py`,
   `train.py`, `GLOBAL_VAR.py`.
3. For every change: identify what changed, why, expected benefit, risks, and the independent
   test that must validate it (project Rules 4–5).
4. Verified candidate behaviour with tests and a controlled end-to-end run.

> **Position statement**: this audit is a *difference analysis*. It does **not** claim the ISDS-X
> candidate is better. Only controlled experiments can decide that.

---

## 2. Summary of differences

| File | Diff size | What changed | Expected benefit | Behavioural risk | Verdict |
|---|---|---|---|---|---|
| `GLOBAL_VAR.py` | none | — | — | — | **IDENTICAL** |
| `rule.py` | small | safe MCC/denominators, richer rule metrics, fitness caching | robustness, no NaN crashers | none in normal data | KEEP |
| `utils.py` | medium | robust parse, linear-memory LCS, **deterministic prediction tie-breaks** | lower memory, deterministic predictions | tie-breaking changes predictions on ties → must measure | TEST FIRST |
| `dpminer.py` | medium | deterministic ordering, support cache, empty guard, `nextentries` fallback | speed, memory, determinism | boundary top-k tie selection can differ → must measure | TEST FIRST |
| `sbpso.py` | large | local RNG, ordered universe, fitness cache, p-best copies, g-best fix, early stop | determinism, correct p-best/g-best semantics | different trajectories at same seed; g-best fix changes results | TEST FIRST |
| `train.py` | medium | per-label seeds, ordered aggregation, explicit params, workers=1 default | fully deterministic pipeline | `workers>1` still needs confirmation | KEEP (workers=1) |

---

## 3. Per-file detail

### 3.1 `GLOBAL_VAR.py`
```python
LAMBDA=0.33
```
Identical in both. No change.

### 3.2 `rule.py`

| Change | Why | Expected benefit | Risks | Independent test |
|---|---|---|---|---|
| `_refresh_metrics()` in `Rule` computes `tn`, `fn`, `precision`, plus new `recall`, `specificity`, `mcc` | expose interpretable rule quality metrics | richer reporting; no extra cost | none — extra attributes are additive | `test_rule_metrics_are_safe_for_zero_denominator` |
| `_safe_mcc()` guards zero denominators (original `np.sqrt(0)` → NaN/`RuntimeWarning`) | original crashes/NaNs on degenerate rule sets | robustness | MCC=0.0 in degenerate cases, whereas original returned NaN | unit test above |
| `get_obj_funtion` returns 0.0 on empty/degenerate input | original had `sub_rules_len<=0` guard but not `rules_size<=0`/`max_rule_len<=0` | robustness | none in normal pipeline | unit test |
| `fitness_function` local dict cache keyed on `tuple(sorted(particle))` | avoid recomputation of identical particles | speed | none — values identical to original (set unions are order-independent) | `test_sbpso_same_seed_same_solution` |

**Note**: the original set `pos_class`/`neg_class` from the *last* rule in the loop; the candidate
uses `sub_rules[0]`. For same-label rules both class sizes are equal, so results are unchanged.

### 3.3 `utils.py`

| Change | Why | Expected benefit | Risks | Independent test |
|---|---|---|---|---|
| `datainput`: `encoding="utf-8"`, skip empty lines, `split("\t",1)` with `ValueError` on malformed rows, `split()` instead of `split(" ")` | original failed on blank lines and treated runs of spaces as empty tokens | robust parsing | dataset is well-formed, so `split()` vs `split(" ")` is byte-identical here; a dataset with double spaces could shift item codes | compare itemset on `question.txt` (verified identical ordering) |
| `_lcs_length_linear()` — O(min(m,n)) memory LCS | original allocated `(m+1)x(n+1)` matrix per prediction (~347 test × avg len) | lower peak memory; same recurrence math | none — LCS length is identical | `test_lcs_matches_hunt_szymanski` |
| `LCS` early-exit when `pattern` empty | original: `len(pattern)=0` → ZeroDivisionError | robustness | none | unit test |
| **`predict_seq` deterministic tie-breaking** — key = `(score, precision, -len(pattern), label)` | original kept the *first* rule on a score tie; rule list order is input-order dependent, hence nondeterministic | deterministic predictions | **CHANGES predictions whenever score ties occur** — a tie that previously went to a later-position rule now goes by precision/length/label. Must measure impact. | `test_prediction_is_deterministic_on_ties`; multi-seed A/B |
| `test_rules` uses first rule's sizes and guards empties | original used last rule and crashed on empty rules | robustness | identical for homogeneous label groups | none needed |

### 3.4 `dpminer.py`

| Change | Why | Expected benefit | Risks | Independent test |
|---|---|---|---|---|
| `nextentries` fallback if `extratools` missing | remove hard dependency | portability | fallback is a plain implementation of the same semantics | `test_topk_order_is_stable` (fallback path) |
| deterministic DFS ordering: `sorted(occurs.items(), key=lambda x: (-key(...), x[0]))` | original: stable-sort by support *only*, preserving `occurs` dict insertion order; per-process `PYTHONHASHSEED` randomization made dict order vary across workers | deterministic mining | **boundary top-k ties**: when supports tie at the k-th slot, original and candidate can keep *different* patterns (order dependent). Rules may differ → must measure | `test_topk_order_is_stable`; end-to-end seed repeats |
| `results.sort(key=lambda x: (-x[0], x[1]))` before returning (original returned heap order) | original order was heap-internal but `run()` re-sorted anyway | deterministic, documented ordering | none in practice | unit test |
| `_cover`/`_support` cache keyed `(tuple(pattern), id(db))` | `get_sup`/`get_covers` rescanned per pattern/iteration | fewer `is_subseq` scans, less repeated work | memory grows with #patterns; bounded by `k * iterations` | profiling runner |
| `if not patterns: break` | original indexed `cmp_patterns[0]` → `IndexError` when topk returned empty | robustness | none | synthetic empty-db test |
| kept `while ... len(self._results) <= max_rule` | faithful to original (which can append up to `max_rule+1` rules) | baseline fidelity | off-by-one is original behaviour — do **not** "fix" silently | rule-count assertions |

### 3.5 `sbpso.py` (highest-risk file)

| Change | Why | Expected benefit | Risks | Independent test |
|---|---|---|---|---|
| **local random state** (`self.rng`, `np.random.default_rng(seed)`) instead of module-level `random.seed(42); np.random.seed(42)` | module-level seeding made every worker process share one stream; task→worker scheduling became the *de facto* seed | reproducible, seed-controlled optimisation | **different number streams than the original at the same seed** → trajectories differ by design | `test_sbpso_same_seed_same_solution` |
| ordered universe `U = tuple(range(len(rules)))` | deterministic iteration/sampling | determinism | subset *set values* identical to original | unit test |
| **p-best copies** (`p_bests = [set(p) for p in particles]`) | original shared the same set objects between `particles` and `p_bests`, so particle mutation silently mutated the "best" | correct cognitive/social memory semantics | **changes search trajectory** (original inadvertently updated both) | multi-seed A/B |
| **g-best selection fix** (`_best_index`; original `if idx > 0` skipped particle 0) | original never committed a g-best improvement whose best particle had index 0 | more reliable g-best | **changes final solution** (bug-fix, not neutral) | multi-seed A/B |
| fitness memoisation keyed `tuple(sorted(particle))` | repeated evaluation of identical particles | speed | values identical | test suite |
| deterministic tournament & sampling (`self.rng.choice`/`sample` on sorted candidates) | original `random.choice(list(set))` depended on set order | determinism | trajectories differ | test suite |
| velocity application uses `discard` instead of `remove` | avoids `KeyError` on double-applied `-` ops | robustness | none in normal flow | unit test |
| optional `early_stop_patience` (default 0 ⇒ disabled) | convergence hook (Phase 20) | speed at the cost of iterations | only when enabled; keep 0 for baseline | convergence runner |
| `adaptive` parameter is stored but **not implemented** (`progress = idx * 0` no-op) | placeholder documented in `IMPROVEMENT_PLAN.md` | none yet | **misleading flag** — must be removed or implemented before claiming "adaptive SBPSO" | — |

### 3.6 `train.py`

| Change | Why | Expected benefit | Risks | Independent test |
|---|---|---|---|---|
| per-label deterministic seeds `_stable_seed(seed, label)` (SHA-256) | each label's SBPSO must not depend on which worker runs it | reproducible parallel execution | none with workers=1 | seed-repeat runs |
| `workers` parameter, **default 1** (sequential) | the only way to guarantee identical results today | fully deterministic default | parallel path (`workers>1`) must still be validated cross-process on the target machine | `run_isdsx.py` seed repeats |
| ordered aggregation via `executor.map` | original iterated the futures dict (insertion-ordered) and *blocked* per future; extend order was label-ordered already, but `map` makes it explicit | clarity; guarantees aggregation order | none | inspection |
| explicit SBPSO hyper-parameters through `fit(...)` | original hard-coded `max_iter=100` and default `c=1` | config-driven experiments (Phase 10) | none | config tests |

> **Defect found**: `fit(..., particles=...)` is parsed but **not used** — `task()` always calls
> `SBPSO(len(rules), ...)`. So `configs/experimental.yaml` `optimization.particles: 20` has no
> effect in the candidate path (original behaves the same — `SBPSO(len(rules), ...)`).
> Decide deliberately: honour `particles` or document that particle count == mined rule count.

---

## 4. Cross-cutting analysis: determinism

### 4.1 Why the original is nondeterministic (evidence-based diagnosis)

7 official runs with the **same seed=42** produced:

| Run (result file) | Accuracy | F1 (macro) | MCC | Rules | Runtime (s) |
|---|---|---|---|---|---|
| baseline_1786946480 | 0.88761 | 0.88751 | 0.78431 | 20 | 78.33 |
| baseline_1786947409 | 0.82133 | 0.81397 | 0.64492 | 17 | 10.08 |
| baseline_1786947426 | 0.85014 | 0.84151 | 0.71648 | 17 | 12.89 |
| baseline_1786954339 | 0.87608 | 0.87604 | 0.76442 | 18 | 41.76 |
| baseline_1786954384 | 0.87320 | 0.87302 | 0.75311 | 18 | 37.11 |
| baseline_1787194706 | 0.83285 | 0.82164 | 0.68595 | 18 | 12.44 |
| baseline_1787194720 | 0.84726 | 0.84724 | 0.70812 | 18 | 12.53 |

**Mean accuracy = 0.856** (min 0.8213, max 0.8876, spread ±3.3%).

Root causes (correcting the earlier Tier-1 note that cited "futures completion order" — the
futures dict is actually iterated in insertion/label order, so aggregation order is already
label-stable):
1. **Shared per-process RNG under `ProcessPoolExecutor`** — on Windows each spawned worker
   re-imports `ISDS.sbpso`, executing `random.seed(42); np.random.seed(42)` once. Task→worker
   assignment is scheduler-nondeterministic, so each label's SBPSO consumes a process RNG stream
   whose base state is unpredictable (and shared if a worker runs more than one task).
2. **Per-process `PYTHONHASHSEED`** — unset ⇒ each spawned process randomises set iteration
   order, affecting `set`→`list` sampling in sbpso and dict ordering in dpminer.
3. The `if idx > 0` g-best bug and shared p-best objects then amplify the differences.

### 4.2 The candidate is deterministic (controlled evidence)

`python ISDS_X/experiments/run_isdsx.py --seeds 42 --workers 1` executed **twice**:

| Run | Accuracy | F1 (macro) | MCC | Rules | avg len |
|---|---|---|---|---|---|
| run 1 | 0.8703170028818443 | 0.8702480368939299 | 0.7676675438404126 | 19 | 1.579 |
| run 2 | 0.8703170028818443 | 0.8702480368939299 | 0.7676675438404126 | 19 | 1.579 |

**Bit-identical.** First fair comparison against the original in *this* environment:
candidate 87.03% sits inside the original's 82.1–88.8% variance band. This is **one** datapoint —
no improvement claim can be made yet (Phase 12 multi-seed is required).

---

## 5. Open items / recommendations

1. **Do not** claim "adaptive SBPSO" until `adaptive` is implemented (currently a no-op flag).
2. Resolve the `fit(particles=...)` dead parameter (honour it or document it).
3. Run the ablation matrix (run_ablation.py plan) — baseline vs LCS vs cached-SBPSO vs
   deterministic-mining vs prediction-tie-break vs all-combined, ≥5 seeds each.
4. Validate `workers>1` determinism; if not reproducible on the target machine, keep workers=1
   as the scientific default.
5. Decide whether deterministic tie-breaking in `predict_seq` is an admitted behavioural change
   (it changes prediction outcomes by construction) — it must be justified by measured results.
6. `run_multiseed.py` / `run_robustness.py` are scaffolds (they write plans, not results); they
   must be implemented before their phases are claimed complete.
7. `run_isdsx.py` overwrites its output JSON on every invocation — add a timestamp suffix or
   append mode so no experiment record is lost (Phase 23 tracking).