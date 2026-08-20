# REPRODUCIBILITY

## Why the original ISDS is nondeterministic

Seven official runs of the untouched original with **the same seed=42** gave
accuracy `0.8213–0.8876` (mean 0.856, ±3.3%). Three interacting causes:

1. **Shared per-process RNG under `ProcessPoolExecutor`.** Each Windows worker
   re-imports `ISDS.sbpso`, executing `random.seed(42); np.random.seed(42)` once
   at import. Task→worker assignment is scheduler-nondeterministic, so each
   label's SBPSO consumes a process RNG stream whose base state is unpredictable
   (and shared if a worker runs more than one task).
2. **Per-process `PYTHONHASHSEED`.** Unset ⇒ each spawned process randomizes set
   iteration order, which affects `set→list` sampling in sbpso and dict ordering
   in dpminer.
3. **Bug fixes that change trajectories.** The original `if idx > 0` g-best check
   skipped particle index 0, and `p_bests` shared set objects with `particles`
   (mutations flowed through). The candidate fixes both, which changes results
   by design.

## How ISDS-X achieves determinism

- **workers=1 is the default** (no process pool ⇒ no scheduling nondeterminism).
- **Per-label deterministic seeds** derived from the experiment seed via SHA-256.
- **Local RNG objects** (`random.Random(seed)`, `np.random.default_rng(seed)`)
  instead of module-level global seeding.
- **Ordered universe** `U = tuple(range(len(rules)))` and sorted sampling/tie-breaking.
- **Deterministic prediction** ties resolved by `(score, precision, -len(pattern), label)`.

### Measured

`python -m isdsx eval --candidate` twice → same `0.8703170028818443` every time.

## Reproducing from a clean environment

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m isdsx eval --candidate        # expect 0.8703 (seed 42)
python -m isdsx multiseed --candidate   # deterministic
python -m isdsx stats --metric accuracy # statistical comparison
```

## Experiment tracking (Phase 23)

Every CLI experiment writes JSON to `results/<experiment>/<name>.json` including
command, candidate flag, seed, configuration, and metrics. Multi-run experiments
store every run row so mean/std can be recomputed.

## Known caveats

- `workers>1` on the candidate is *not* guaranteed bit-identical across machines;
  verify before scientific use.
- Deterministic prediction tie-breaking is an admitted behavioural change (see
  `ISDS_X/docs/FILE_AUDIT.md`) — validated statistically (Δ accuracy not
  significant).