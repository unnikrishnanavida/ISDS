# FINAL PRESENTATION — ISDS vs ISDS-X

## System architecture

```
┌────────────────────────────────────────────────────────────┐
│ dataset/question.txt (label<TAB>tokens)                    │
└───────────────┬────────────────────────────────────────────┘
                ▼
┌────────────────────────────────────────────────────────────┐
│  Engine (isdsx/engine.py) - load → split → fit → predict   │
│  ┌────────────┐    ┌──────────────┐    ┌────────────────┐  │
│  │ DPMinier   │ →  │  SBPSO       │ →  │ Rule selection │  │
│  │ top-k      │    │  subset PSO  │    │ + optional     │  │
│  │ patterns   │    │  (adaptive/  │    │ local search   │  │
│  │ (cached)   │    │  diversified)│    │                │  │
│  └────────────┘    └──────────────┘    └────────────────┘  │
└───────────────────────────┬────────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────────┐
│ predict_seq (LCS-based scoring) → label + match type       │
└───────────────────────────┬────────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────────┐
│ isdsx/metrics.py → accuracy/F1/MCC/... → results/*.json    │
└────────────────────────────────────────────────────────────┘
```

## Data flow diagram

`raw file → tokenize → encode → train/test split → mine per-label rules →
 optimize rule subset → classify → evaluate → record`

## Rule mining flowchart (DPMinier)

```
start with full forward db
  │
  ▼
top-k(patterns by support) ◄── deterministic DFS over nextentries
  │
  ▼
rank candidates by relative risk (pos_sup / neg_sup)
  │
  ▼
best rule >> 1? ──no──► stop
  │yes
  ▼
remove covered rows from forward db; record Rule(pos/neg covers)
  │
  └──► repeat until forward db empty or max_rule reached
```

## SBPSO flowchart

```
initialize particles (random rule subsets, seeded)
  │
  ▼
evaluate fitness (MCC + complexity + optional coverage/confidence)
  │
  ▼
update pbest / gbest (deterministic tie-breaking)
  │
  ▼
for each iteration:
  adaptive coefficients (exploration→exploitation)
  update velocity (+/- rule ops) via tournament
  stagnation? → diversify/restart
  early-stop? → break
  │
  ▼
best rule subset → local search refinement (optional)
```

## Experimental pipeline

```
baseline config (YAML) → run_pipeline (engine) → metrics
        ▼
multiseed (8 seeds) → stats (paired t-test / Wilcoxon / bootstrap)
crossval (5-fold)  → robustness (noise) → durability → scalability
ablation (A→E)     → hpo (random search) → profile/memory → converge
```

## Headline comparison (see results/*.json & docs/RESULTS.md)

| | ORIGINAL ISDS | PROPOSED ISDS-X |
|---|---|---|
| Reproducibility | ✗ ±3.3% acc variance, same seed | ✓ bit-identical |
| Runtime (mean) | ~9.2 s | ~4.0 s (-56%) |
| Accuracy (8 seeds) | 0.857 ± 0.036 | 0.856 ± 0.028 |
| MCC | 0.735 ± 0.059 | 0.745 ± 0.043 |
| 5-fold acc (mean/std) | 0.829 / 0.046 | 0.859 / 0.008 |
| Rule count | 17.5 ± 2.6 | 16.1 ± 1.9 |
| G-best correctness | bug (idx>0) | fixed |
| p-best integrity | shared objects | copied |
| Rule metrics | precision only | precision/recall/specificity/MCC |

## Take-away for the viva

> ISDS-X does not chase a 90% figure that the dataset does not honestly support.
> It delivers **reproducibility, determinism, correctness fixes, clean multiobjective
> fitness, adaptive search, and ~2× speedup at statistically equivalent quality** —
> each change independently measured in `results/`.