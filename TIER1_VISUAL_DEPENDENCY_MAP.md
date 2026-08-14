# TIER 1 VISUAL DEPENDENCY MAP

## Component Dependencies

```
User Command
    │
    ├─→ python experiments/run_baseline.py
    │
    └─→ [run_baseline.py]
        │
        ├─→ imports config
        │   └─→ [src/isdsx/config/config.py]
        │       └─→ uses YAML parser to read
        │           └─→ [configs/baseline.yaml]
        │
        ├─→ imports logging
        │   └─→ [src/isdsx/utils/logging.py]
        │       └─→ writes logs to
        │           └─→ [results/baseline/*.log]
        │
        ├─→ imports reproducibility
        │   └─→ [src/isdsx/utils/reproducibility.py]
        │       └─→ calls set_seed(42)
        │           └─→ sets random.seed + numpy.seed
        │
        ├─→ imports original ISDS
        │   ├─→ [ISDS/__init__.py]
        │   ├─→ [ISDS/utils.py] (datainput, predict_seq)
        │   ├─→ [ISDS/train.py] (fit)
        │   ├─→ [ISDS/dpminer.py]
        │   ├─→ [ISDS/sbpso.py]
        │   ├─→ [ISDS/rule.py]
        │   └─→ [ISDS/GLOBAL_VAR.py]
        │
        └─→ reads data
            └─→ [dataset/question.txt]
                └─→ outputs results to
                    └─→ [results/baseline/baseline_*.json]
                    └─→ [results/baseline/ISDS-X_*.log]
```

---

## File Import Graph

```
experiments/run_baseline.py
    │
    ├── import sys, json, time
    ├── from pathlib import Path
    ├── from sklearn.* import (accuracy, precision, recall, f1, train_test_split)
    │
    ├── from isdsx.config import load_config
    │   └── [src/isdsx/config/config.py]
    │       └── import yaml, pathlib, dataclasses
    │
    ├── from isdsx.utils.logging import ExperimentLogger
    │   └── [src/isdsx/utils/logging.py]
    │       └── import logging, sys, pathlib, datetime
    │
    ├── from isdsx.utils.reproducibility import set_seed, create_reproducibility_record
    │   └── [src/isdsx/utils/reproducibility.py]
    │       └── import random, numpy, subprocess, datetime
    │
    └── from ISDS.utils import datainput, predict_seq
    └── from ISDS.train import fit
        └── [ISDS/__init__.py]
        └── [ISDS modules] (UNCHANGED)
```

---

## Configuration Loading Flow

```
configs/baseline.yaml (YAML file)
    │
    └─→ load_config("configs/baseline.yaml")
        └─→ [config.py]
            └─→ Config.from_yaml()
                └─→ yaml.safe_load()
                └─→ Returns: Config(
                        experiment={...},
                        data={...},
                        mining={...},
                        optimization={...},
                        objective_function={...},
                        output={...}
                    )
                    
Then accessed via:
    config.get("experiment.seed")        # → 42
    config.get("data.filepath")         # → "./dataset/question.txt"
    config.get("mining.k")              # → 700
    config.get("output.results_dir")    # → "./results/baseline"
```

---

## Experiment Execution Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                    experiments/run_baseline.py                       │
└─────────────────────────────────────────────────────────────────────┘
                                │
                    ┌───────────┴────────────┐
                    │                        │
                    ▼                        ▼
        ┌─────────────────────┐  ┌──────────────────────┐
        │  Load Configuration │  │  Setup Logging       │
        │ (configs/baseline)  │  │ (results/baseline/)  │
        └─────────────────────┘  └──────────────────────┘
                    │                        │
                    └───────────┬────────────┘
                                │
                    ┌───────────┴────────────┐
                    │                        │
                    ▼                        ▼
        ┌─────────────────────┐  ┌──────────────────────┐
        │  Set Random Seed    │  │  Log Configuration   │
        │      (seed=42)      │  │                      │
        └─────────────────────┘  └──────────────────────┘
                    │
                    ▼
        ┌─────────────────────────────────────────────┐
        │ PHASE 1: DATA LOADING                       │
        │ - Load dataset/question.txt                 │
        │ - Extract vocabulary, statistics            │
        │ - Encode sequences                          │
        │ - Log: num_samples, vocab_size, num_classes │
        └─────────────────────────────────────────────┘
                    │
                    ▼
        ┌─────────────────────────────────────────────┐
        │ PHASE 2: TRAIN/TEST SPLIT                   │
        │ - Split 80/20 with seed=42                  │
        │ - Log: train_samples, test_samples          │
        └─────────────────────────────────────────────┘
                    │
                    ▼
        ┌─────────────────────────────────────────────┐
        │ PHASE 3: PATTERN MINING & RULE GENERATION   │
        │ - Call ISDS.train.fit()                     │
        │ - (Original ISDS code - UNCHANGED)          │
        │ - Log: total_rules, mining_time             │
        └─────────────────────────────────────────────┘
                    │
                    ▼
        ┌─────────────────────────────────────────────┐
        │ PHASE 4: PREDICTION                         │
        │ - For each test sample:                      │
        │   call predict_seq()                        │
        │ - Log: prediction_time, time_per_sample     │
        └─────────────────────────────────────────────┘
                    │
                    ▼
        ┌─────────────────────────────────────────────┐
        │ PHASE 5: EVALUATION                         │
        │ - Compute: accuracy, precision, recall, F1  │
        │ - Log: all metrics                          │
        │ - Compare: accuracy vs target (0.8530)      │
        └─────────────────────────────────────────────┘
                    │
                    ▼
        ┌─────────────────────────────────────────────┐
        │ PHASE 6: SAVE RESULTS                       │
        │ - Create reproducibility_record:            │
        │   ├─ timestamp                              │
        │   ├─ seed                                   │
        │   ├─ config (full)                          │
        │   ├─ results (metrics)                      │
        │   ├─ environment (Python version)           │
        │   └─ git (commit, branch, dirty)            │
        │ - Save to: results/baseline/baseline_*.json │
        │ - Log: saved to file                        │
        └─────────────────────────────────────────────┘
                    │
                    ▼
        ┌─────────────────────────────────────────────┐
        │ FINAL REPORT                                │
        │ - Print summary to console                  │
        │ - Close log files                           │
        │ - Exit with results dict                    │
        └─────────────────────────────────────────────┘
```

---

## File Change Summary

### NEW FILES (11)

| File | Lines | Purpose |
|------|-------|---------|
| `configs/baseline.yaml` | 30 | Configuration for 85.30% baseline |
| `src/isdsx/__init__.py` | 8 | Package initialization |
| `src/isdsx/config/__init__.py` | 1 | Package marker |
| `src/isdsx/config/config.py` | 60 | Configuration loading + validation |
| `src/isdsx/utils/__init__.py` | 1 | Package marker |
| `src/isdsx/utils/logging.py` | 90 | Structured experiment logging |
| `src/isdsx/utils/reproducibility.py` | 80 | Seed + reproducibility record |
| `experiments/run_baseline.py` | 250 | Main baseline reproduction script |
| `pyproject.toml` | 25 | Python project config |
| `results/baseline/.gitkeep` | 0 | Directory marker |
| `.gitignore` | 30 | Version control ignore rules |

**Total new lines**: ~575 lines of new infrastructure

### MODIFIED FILES (3)

| File | Changes | Impact |
|------|---------|--------|
| `ISDS/__init__.py` | Create if missing (1 line) | Enables `from ISDS.train import fit` |
| `example.py` | Add docstring (5 lines) | Just documentation |
| `requirements.txt` | Add/verify deps (if needed) | Dependency management |

**Total changes**: ~6 lines of minimal modification

### UNCHANGED FILES (7)

| File | Status |
|------|--------|
| `ISDS/dpminer.py` | 🟢 100% unchanged |
| `ISDS/rule.py` | 🟢 100% unchanged |
| `ISDS/sbpso.py` | 🟢 100% unchanged |
| `ISDS/train.py` | 🟢 100% unchanged |
| `ISDS/utils.py` | 🟢 100% unchanged |
| `ISDS/GLOBAL_VAR.py` | 🟢 100% unchanged |
| `dataset/question.txt` | 🟢 100% unchanged |

---

## Directory Tree After Implementation

```
ISDS-main/                          (project root)
│
├── configs/                         (★ NEW DIRECTORY)
│   └── baseline.yaml               (★ NEW)
│
├── src/                            (★ NEW DIRECTORY)
│   └── isdsx/                      (★ NEW PACKAGE)
│       ├── __init__.py             (★ NEW)
│       ├── config/                 (★ NEW)
│       │   ├── __init__.py         (★ NEW)
│       │   └── config.py           (★ NEW) 
│       └── utils/                  (★ NEW)
│           ├── __init__.py         (★ NEW)
│           ├── logging.py          (★ NEW)
│           └── reproducibility.py  (★ NEW)
│
├── experiments/                     (★ NEW DIRECTORY)
│   └── run_baseline.py             (★ NEW)
│
├── results/                         (★ NEW DIRECTORY)
│   └── baseline/                   (★ NEW)
│       └── .gitkeep                (★ NEW)
│
├── ISDS/                           (✓ EXISTING)
│   ├── __init__.py                 (★ NEW if missing)
│   ├── dpminer.py                  (✓ unchanged)
│   ├── GLOBAL_VAR.py               (✓ unchanged)
│   ├── rule.py                     (✓ unchanged)
│   ├── sbpso.py                    (✓ unchanged)
│   ├── train.py                    (✓ unchanged)
│   └── utils.py                    (✓ unchanged)
│
├── dataset/                        (✓ EXISTING)
│   └── question.txt                (✓ unchanged)
│
├── example.py                      (⚠ MODIFIED - docstring only)
├── baseline_v0.md                  (✓ unchanged)
├── README.md                       (✓ unchanged)
├── LICENSE                         (✓ unchanged)
├── requirements.txt                (⚠ MODIFIED if needed)
├── pyproject.toml                  (★ NEW)
├── .gitignore                      (★ NEW)
└── TIER1_IMPLEMENTATION_PLAN.md    (★ NEW - this plan doc)
```

---

## Usage Examples After Implementation

### Run with default config
```bash
$ cd ISDS-main
$ python experiments/run_baseline.py
```

### Run with custom config
```bash
$ python experiments/run_baseline.py --config configs/baseline.yaml
```

### Install as package (optional)
```bash
$ pip install -e .  # Install in development mode
$ python -c "from isdsx.config import load_config; print(load_config('configs/baseline.yaml'))"
```

### Check results
```bash
$ ls results/baseline/
baseline_20260814_101542.json      # Results with reproducibility record
ISDS-X_20260814_101542.log         # Full execution log
```

### View results
```bash
$ cat results/baseline/baseline_*.json | python -m json.tool
```

---

## Verification Checklist

Run these commands after implementation to verify everything works:

```bash
# 1. Check files exist
ls -la configs/baseline.yaml
ls -la src/isdsx/config/config.py
ls -la src/isdsx/utils/logging.py
ls -la experiments/run_baseline.py

# 2. Check Python syntax
python -m py_compile src/isdsx/config/config.py
python -m py_compile src/isdsx/utils/logging.py
python -m py_compile experiments/run_baseline.py

# 3. Test imports
python -c "from isdsx.config import load_config; print('✓ config imports OK')"
python -c "from isdsx.utils.logging import ExperimentLogger; print('✓ logging imports OK')"
python -c "from ISDS.train import fit; print('✓ ISDS imports OK')"

# 4. Load config
python -c "from isdsx.config import load_config; c = load_config('configs/baseline.yaml'); print(f'✓ Config loaded, seed={c.get(\"experiment.seed\")}')"

# 5. Run baseline
python experiments/run_baseline.py

# 6. Check results
ls -la results/baseline/
```

---

## Summary of What Gets Built

✅ **Configuration System** → Externalizes hardcoded parameters  
✅ **Logging System** → Full visibility into execution  
✅ **Reproducibility** → Git commit + seed recorded  
✅ **Results Storage** → JSON with all metadata  
✅ **Entry Script** → Clean, repeatable execution  
✅ **Package Structure** → Professional Python layout  

❌ **NO Algorithm Changes** → Original ISDS completely untouched  
❌ **NO Output Changes** → Still produces 85.30% accuracy  

---

## Size Estimate

- Total new files: 11
- Total lines added: ~600
- Total lines modified: ~10
- Estimated time to implement: 15-20 minutes
- Estimated time to verify: 10 minutes
- **Total: ~30 minutes**

---

## Ready to Proceed?

This plan shows EXACTLY what will be created. No surprises.

When you give the go-ahead, I will:

1. ✅ Create all 11 new files (exact content shown above)
2. ✅ Modify 3 existing files (minimal changes)
3. ✅ Run verification tests
4. ✅ Confirm 85.30% baseline accuracy
5. ✅ Show results in results/baseline/

**Approve implementation?**

