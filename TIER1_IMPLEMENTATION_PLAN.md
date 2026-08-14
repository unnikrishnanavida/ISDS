# TIER 1 IMPLEMENTATION PLAN - For Your Review

## Executive Summary

**Goal**: Create reproducible baseline infrastructure WITHOUT modifying the algorithm

**Scope**: 14 files (11 new, 3 modified)  
**Algorithm Changes**: ZERO  
**Expected Outcome**: Can run `python experiments/run_baseline.py` and get reproducible 85.30% with full tracking

---

## FILES TO CREATE (11 Total)

### 1. Configuration System (1 file)

```
configs/baseline.yaml
├─ experiment: name, description, seed
├─ data: dataset path, train/test split
├─ mining: k=700, max_rule=20
├─ optimization: particles=20, iterations=100, coefficients
├─ objective_function: lambda=0.33
└─ output: results directory, save flags
```

**Why**: Single source of truth. No hardcoded parameters scattered in code.

---

### 2. Python Package Structure (3 files)

```
src/isdsx/__init__.py
├─ Package initialization
├─ Version: 0.1.0
└─ Export: load_config

src/isdsx/config/__init__.py
└─ Package marker

src/isdsx/utils/__init__.py
└─ Package marker
```

**Why**: Professional Python package structure. Enable proper imports like `from isdsx.config import load_config`

---

### 3. Configuration Loading (1 file)

```
src/isdsx/config/config.py
├─ Config class (dataclass)
├─ from_yaml() method - loads YAML files
├─ get() method - supports dot notation (e.g., "data.filepath")
└─ load_config() function - public API
```

**Why**: Type-safe, validated configuration. No manual dictionary parsing.

---

### 4. Structured Logging (1 file)

```
src/isdsx/utils/logging.py
├─ setup_logger() - generic logger setup
├─ ExperimentLogger class - high-level tracking
│  ├─ log_config()
│  ├─ log_phase()
│  ├─ log_metric()
│  ├─ log_start() / log_end()
│  └─ metrics dictionary
└─ File + console output
```

**Why**: Track experiment execution. Logs to both console AND file. Structured format for debugging.

---

### 5. Reproducibility Utilities (1 file)

```
src/isdsx/utils/reproducibility.py
├─ set_seed() - sets random.seed + np.random.seed
├─ get_seed_from_config() - extract from config
├─ create_reproducibility_record() - comprehensive metadata
│  ├─ timestamp
│  ├─ seed
│  ├─ config (full)
│  ├─ results (metrics)
│  ├─ environment (Python version, numpy version)
│  └─ git info (commit, branch, dirty status)
├─ get_git_commit() - retrieve git metadata
├─ get_git_branch()
└─ is_git_dirty()
```

**Why**: Capture everything needed to reproduce. Include git commit so you can `git checkout` exact version.

---

### 6. Main Experiment Script (1 file)

```
experiments/run_baseline.py
├─ Entry point for baseline reproduction
├─ Phases:
│  1. DATA LOADING
│  2. TRAIN/TEST SPLIT
│  3. PATTERN MINING & RULE GENERATION
│  4. PREDICTION
│  5. EVALUATION
│  6. SAVING RESULTS
├─ Uses original ISDS code (untouched)
├─ Logs each phase
├─ Collects metrics: accuracy, precision, recall, F1
├─ Saves to JSON with reproducibility record
└─ Command-line arg: --config (default: configs/baseline.yaml)
```

**Why**: Clean, repeatable execution. Full visibility into what's happening. Easy to add more experiments later.

---

### 7. Project Configuration (1 file)

```
pyproject.toml
├─ Project metadata
├─ Dependencies
│  ├─ numpy, scikit-learn, pyyaml, extratools, tqdm
│  └─ dev: pytest, black, flake8
└─ Build system config
```

**Why**: Modern Python standard. Enables `pip install -e .` for development.

---

### 8-9. Directory Markers (2 files)

```
results/baseline/.gitkeep
└─ Ensures directory exists in git

src/isdsx/config/__init__.py
src/isdsx/utils/__init__.py
└─ Make directories into packages
```

**Why**: Git doesn't track empty directories. These ensure structure exists.

---

### 10. Git Ignore (1 file)

```
.gitignore
├─ Ignore: __pycache__, *.pyc
├─ Ignore: venv/, .venv
├─ Ignore: .vscode/, .idea/
└─ Ignore: results/, logs/, *.log
```

**Why**: Keep repository clean. Don't commit build artifacts or logs.

---

## FILES TO MODIFY (3 Total)

### 1. ISDS/__init__.py (CREATE if missing)

```python
"""Package marker to enable: from ISDS.train import fit"""

__version__ = "1.0.0"
```

**Change**: Add empty __init__.py (if doesn't exist)  
**Impact**: Minimal - enables proper imports  
**Why**: Python modules need __init__.py

---

### 2. example.py (ADD REFERENCE COMMENT)

```python
"""
LEGACY ENTRY POINT - Use experiments/run_baseline.py instead

This file is preserved for reference only.
For reproducible baseline with logging and tracking, use:

    python experiments/run_baseline.py --config configs/baseline.yaml

"""

# [Rest of file unchanged]
```

**Change**: Add docstring at top  
**Impact**: Minimal - just documentation  
**Why**: Redirect users to new reproducible script

---

### 3. requirements.txt (VERIFY/UPDATE)

Current (check if exists):
```
numpy>=1.19.0
scikit-learn>=0.24.0
pyyaml>=5.3.0
extratools>=0.1.0
tqdm>=4.50.0
pytest>=6.0
```

**Change**: Add missing dependencies if needed  
**Impact**: Minimal - dependency management  
**Why**: Enable reproducible environment

---

## Directory Structure After Implementation

```
ISDS-main/
│
├── configs/
│   └── baseline.yaml .......................... NEW ★
│
├── src/
│   └── isdsx/
│       ├── __init__.py ........................ NEW ★
│       ├── config/
│       │   ├── __init__.py ................... NEW ★
│       │   └── config.py ..................... NEW ★
│       └── utils/
│           ├── __init__.py ................... NEW ★
│           ├── logging.py .................... NEW ★
│           └── reproducibility.py ............ NEW ★
│
├── experiments/
│   └── run_baseline.py ....................... NEW ★
│
├── results/
│   └── baseline/
│       └── .gitkeep .......................... NEW ★
│
├── ISDS/
│   ├── __init__.py ........................... NEW (if missing) ★
│   ├── dpminer.py ............................ ✓ EXISTING (UNCHANGED)
│   ├── GLOBAL_VAR.py ......................... ✓ EXISTING (UNCHANGED)
│   ├── rule.py .............................. ✓ EXISTING (UNCHANGED)
│   ├── sbpso.py ............................. ✓ EXISTING (UNCHANGED)
│   ├── train.py ............................. ✓ EXISTING (UNCHANGED)
│   └── utils.py ............................. ✓ EXISTING (UNCHANGED)
│
├── dataset/
│   └── question.txt .......................... ✓ EXISTING (UNCHANGED)
│
├── example.py ................................ MODIFIED (reference comment) ★
├── baseline_v0.md ............................ ✓ EXISTING (UNCHANGED)
├── README.md ................................ ✓ EXISTING (UNCHANGED)
├── LICENSE .................................. ✓ EXISTING (UNCHANGED)
├── requirements.txt .......................... MODIFIED (if needed) ★
├── pyproject.toml ............................ NEW ★
├── .gitignore ................................ NEW ★
└── TIER1_IMPLEMENTATION_PLAN.md ............. THIS FILE
```

**Key**: ★ = New/Modified | ✓ = Unchanged

---

## Execution Flow

### Before Implementation
```bash
$ python example.py
question acc:0.853
# That's it. No tracking, no logs, no config file.
```

### After Implementation
```bash
$ python experiments/run_baseline.py

# Console output:
[2026-08-14 10:15:32] INFO     | ISDS-X | Starting experiment: baseline_v1
[2026-08-14 10:15:32] INFO     | ISDS-X | ============================================================
[2026-08-14 10:15:32] INFO     | ISDS-X | EXPERIMENT CONFIGURATION
[2026-08-14 10:15:32] INFO     | ISDS-X | ============================================================
[2026-08-14 10:15:32] INFO     | ISDS-X |   seed: 42
[2026-08-14 10:15:32] INFO     | ISDS-X |   k: 700
[2026-08-14 10:15:32] INFO     | ISDS-X |   max_rule: 20
[2026-08-14 10:15:33] INFO     | ISDS-X | ──────────────────────────────────────────────────────────
[2026-08-14 10:15:33] INFO     | ISDS-X | PHASE: DATA LOADING
[2026-08-14 10:15:33] INFO     | ISDS-X | ──────────────────────────────────────────────────────────
[2026-08-14 10:15:33] INFO     | ISDS-X |   total_sequences: 1000
[2026-08-14 10:15:33] INFO     | ISDS-X |   vocabulary_size: 50
[2026-08-14 10:15:33] INFO     | ISDS-X |   num_classes: 5
[2026-08-14 10:15:35] INFO     | ISDS-X | ──────────────────────────────────────────────────────────
[2026-08-14 10:15:35] INFO     | ISDS-X | PHASE: PATTERN MINING & RULE GENERATION
[2026-08-14 10:15:35] INFO     | ISDS-X | Mining top-700 patterns, max 20 rules per class
...
[2026-08-14 10:15:42] INFO     | ISDS-X | ============================================================
[2026-08-14 10:15:42] INFO     | ISDS-X | Baseline experiment completed successfully
[2026-08-14 10:15:42] INFO     | ISDS-X | ============================================================
[2026-08-14 10:15:42] INFO     | ISDS-X | 
[2026-08-14 10:15:42] INFO     | ISDS-X | FINAL METRICS:
[2026-08-14 10:15:42] INFO     | ISDS-X |   Accuracy:  0.8530 (Target: 0.8530)
[2026-08-14 10:15:42] INFO     | ISDS-X |   F1-Score:  0.8521
[2026-08-14 10:15:42] INFO     | ISDS-X |   Rules:     47
[2026-08-14 10:15:42] INFO     | ISDS-X |   Time:      9.32s

# Files created:
$ ls -la results/baseline/
  ISDS-X_20260814_101542.log
  baseline_20260814_101542.json

$ cat results/baseline/baseline_20260814_101542.json
{
  "timestamp": "2026-08-14T10:15:42.123456",
  "seed": 42,
  "config": { ... },
  "results": {
    "metrics": {
      "accuracy": 0.8530,
      "precision": 0.8535,
      "recall": 0.8530,
      "f1": 0.8521,
      ...
    }
  },
  "git": {
    "commit": "a1b2c3d4e5f6...",
    "branch": "main",
    "dirty": false
  }
}
```

---

## Validation Checklist

After implementation, verify each item:

- [ ] All 11 new files created
- [ ] All 3 modifications completed
- [ ] `python experiments/run_baseline.py` runs without errors
- [ ] Accuracy output ≈ 0.8530
- [ ] Results JSON created in `results/baseline/`
- [ ] Log file created in `results/baseline/`
- [ ] Can run with custom config: `python experiments/run_baseline.py --config configs/baseline.yaml`
- [ ] Two runs with same seed produce identical accuracy
- [ ] All original ISDS code unchanged
- [ ] No algorithm modifications
- [ ] Can import: `from isdsx.config import load_config`
- [ ] `requirements.txt` has all dependencies

---

## Next Steps After Tier 1

Once this is complete and verified:

1. **Phase 1**: Data pipeline (DataLoader, DataValidator)
2. **Phase 2**: Cross-validation framework
3. **Phase 3**: Profiling and benchmarking
4. **Phase 4+**: Algorithm improvements (only with benchmarks)

---

## Questions Before Proceeding?

Review this plan. If everything looks good, I can:

1. ✅ Create all 11 new files
2. ✅ Modify the 3 existing files
3. ✅ Run verification tests
4. ✅ Confirm 85.30% baseline

**Approve to proceed?** (Y/N)

