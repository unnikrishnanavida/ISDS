# ISDS-X Stage 5: Architecture Restructuring Report

## Completion Status

Stage 5 completed the package-boundary and responsibility migration without changing algorithm formulas or modifying the original `ISDS/` baseline source. The final result remains a transition architecture: new owned package paths are primary, while temporary compatibility shims preserve existing scripts and imports.

## Before and After

### Before migration

```text
ISDS/                         original baseline
ISDS_original_backup/         exact baseline copy
ISDS_X/ISDS/                  candidate core
isdsx/                        flat infrastructure and models
scripts/                      standalone runners
experiments/                  baseline runner
config/ tests/ docs/results   existing project surfaces
```

Baseline/candidate distinction depended on `sys.path` ordering and `sys.modules` eviction in multiple runners/tests.

### After migration

```text
baseline/
  original_isds/              explicit baseline adapter; no copied algorithm source

ISDS/                         preserved original implementation
ISDS_original_backup/         preserved baseline archive

isdsx/
  core/                       candidate DPMiner, Rule, SBPSO, Train, Objective,
                              LocalSearch, candidate Utils, configuration
  data/                       loading and split helpers
  matching/                   ordinary LCS, Weighted LCS, TF-IDF weights,
                              matcher/weight contracts
  models/                     DecisionSet and hybrid showcase
  features/                   binary/count/TF-IDF and length representations
  evaluation/                 metrics, reproducibility, thresholds/statistics
  experiments/                engine, Stage 1, Stage 2 workflows
  artifacts/                  common JSON/run-directory writer
  cli.py / __main__.py        public CLI entry points

ISDS_X/ISDS/                  compatibility shims to isdsx.core
  legacy isdsx/*.py           compatibility shims to migrated modules

pyproject.toml
configs/
docs/
results/
scripts/
tests/
```

## Architecture Audit Findings

- `ISDS/` and `ISDS_original_backup/` contain byte-identical original algorithm code.
- The candidate implementation lived under `ISDS_X/ISDS/` and could be confused with the baseline through `import ISDS`.
- `_activate_package()` and candidate test conftests mutated `sys.path` or `sys.modules`.
- DPMiner, Rule, SBPSO, Train, Objective, LocalSearch, and Utils had no stable candidate namespace.
- Metrics, reproducibility, feature representation, showcase, matching, and experiment engine responsibilities were mixed across flat modules.
- Data loading and split helpers were duplicated in Engine, Stage 1, Stage 2, and scripts.
- Artifact filenames were sometimes fixed, allowing accidental overwrite.
- No confirmed circular import was found, but package-shadow imports created hidden coupling.

## Files Moved or Consolidated

### Candidate core moves

- `ISDS_X/ISDS/dpminer.py` -> `isdsx/core/dpminer.py`
- `ISDS_X/ISDS/rule.py` -> `isdsx/core/rule.py`
- `ISDS_X/ISDS/sbpso.py` -> `isdsx/core/sbpso.py`
- `ISDS_X/ISDS/train.py` -> `isdsx/core/train.py`
- `ISDS_X/ISDS/objectives.py` -> `isdsx/core/objectives.py`
- `ISDS_X/ISDS/localsearch.py` -> `isdsx/core/localsearch.py`
- `ISDS_X/ISDS/utils.py` -> `isdsx/core/utils.py`
- `ISDS_X/ISDS/GLOBAL_VAR.py` -> `isdsx/core/GLOBAL_VAR.py`

### Matching, model, feature, and infrastructure moves

- `isdsx/weighted_lcs.py` -> `isdsx/matching/weighted_lcs.py`
- `isdsx/tfidf_weights.py` -> `isdsx/matching/tfidf_weights.py`
- `isdsx/decision_set.py` -> `isdsx/models/decision_set.py`
- `isdsx/showcase.py` -> `isdsx/models/showcase.py`
- `isdsx/features.py` -> `isdsx/features/representations.py`
- `isdsx/metrics.py` -> `isdsx/evaluation/metrics.py`
- `isdsx/reproducibility.py` -> `isdsx/evaluation/reproducibility.py`
- `isdsx/config.py` -> `isdsx/core/configuration.py`
- `isdsx/engine.py` -> `isdsx/experiments/engine.py`
- `isdsx/stage1.py` -> `isdsx/experiments/stage1.py`
- `isdsx/stage2.py` -> `isdsx/experiments/stage2.py`

### Created boundaries

- `baseline/original_isds/__init__.py`
- `isdsx/matching/interfaces.py`
- `isdsx/matching/ordinary_lcs.py`
- `isdsx/data/loading.py`
- `isdsx/data/splitting.py`
- `isdsx/artifacts/writer.py`
- `isdsx/core/__init__.py`
- Package `__init__.py` files for new responsibility directories
- `pyproject.toml`
- `tests/test_architecture_boundaries.py`
- `docs/ARCHITECTURE_MIGRATION.md`
- `docs/MODULE_RESPONSIBILITIES.md`
- `docs/STAGE5_ARCHITECTURE_REPORT.md`

### Compatibility shims

Temporary shims now re-export implementations rather than copying bodies:

- `ISDS_X/ISDS/{dpminer,rule,sbpso,train,objectives,localsearch,utils,GLOBAL_VAR}.py`
- `isdsx/{metrics,reproducibility,config,features,weighted_lcs,tfidf_weights,decision_set,showcase,engine,stage1,stage2}.py`

These shims are intended for migration and external compatibility. They should be removed only after standalone scripts and external import users are migrated and explicit removal smoke tests pass.

No source file was removed. No algorithm implementation was merged or duplicated as a new copy. The original and archive baseline packages remain independent files.

## Baseline and Candidate Isolation

- `ISDS/` is never rewritten or package-moved.
- `baseline.original_isds` re-exports `ISDS` objects and owns no algorithm implementation.
- Candidate imports use `isdsx.core` explicitly.
- The CLI `_activate_package()` compatibility function no longer changes `sys.path` or `sys.modules`.
- Candidate test conftests no longer shadow `ISDS`.
- Baseline and candidate DPMinier classes were independently imported and verified to be distinct.
- Candidate compatibility shims were verified to resolve to the same core DPMinier class.

## Artifact and Provenance Improvements

- `_record()` now writes timestamped CLI artifact filenames instead of fixed names.
- Stage 1 and Stage 2 already use unique run directories.
- Final holdout run uses a unique run directory.
- Stage 2 run directories contain metrics, per-example predictions, fold details, optimizer traces, and chart PNGs.
- Artifact helpers include provenance-ready JSON writing and no-overwrite run-directory creation.
- `pyproject.toml` enables editable installation and a `isdsx` console entry point.

## CLI and Experiment Compatibility

Verified commands:

```powershell
python -m isdsx --help
python -m isdsx eval --config configs/baseline.yaml
python -m isdsx eval --config configs/baseline.yaml --candidate
python -m isdsx stage1 --help
python -m isdsx stage2 --help
python experiments/run_baseline.py --config configs/baseline.yaml
python -m isdsx experiment --config configs/final.yaml
```

Observed smoke results:

- Original baseline command completed with 17 rules and 83.5735% accuracy on its existing 80/20 runner split.
- Candidate CLI evaluation completed with 18 rules and 88.1844% accuracy on the same CLI 80/20 protocol.
- Candidate eval artifact was created at `results/eval/eval_candidate_42_20261208T143904Z.json`, confirming timestamped writer behavior.
- Editable package installation succeeded.
- An external process outside the repository imported both baseline and candidate explicitly successfully.
- Full test suite: 50 passed in 31.88 seconds.

CLI smoke metrics are implementation/architecture compatibility checks, not additions to historical or Stage 1/Stage 2 research claims.

## Testing

Pre-Stage 5 test baseline: 45 passed.
Post-Stage 5 test suite: 50 passed.

Added tests verify:

- Baseline/candidate implementations are distinct.
- Candidate compatibility shims resolve to core implementations.
- `_activate_package()` does not mutate `sys.path` or `sys.modules`.
- The baseline adapter re-exports the original baseline.
- Artifact run creation refuses overwrite.

## Remaining Technical Debt

- Standalone scripts still contain some project-root `sys.path` insertion and some legacy imports. They remain callable via compatibility shims but should be migrated or marked compatibility-only.
- `ISDS_X/ISDS/` compatibility shims remain because the old test/script surface is not fully removed.
- Legacy flat `isdsx/*.py` compatibility shims remain for the same reason.
- HPO, scripts, API, audit, and some profiling modules contain repeated orchestration logic that may benefit from a common runner/artifact layer.
- `weighted_fitness.py` remains experimentally limited: it contains a self-match proxy rather than a validated discrimination objective and should not be reported as a production contribution.
- The original baseline SBPSO remains nondeterministic under process scheduling and set iteration in its historical implementation.
- Tracemalloc only measures Python allocations; native library/child-process memory is not included.
- The full Stage 2 and Stage 5 run results remain separate, and no historical artifact was replaced by architectural validation.

## Files Removed

No source, historical artifact, algorithm implementation, test, or baseline file was removed.

## Functionality Not Safely Migrated

- Standalone scripts that directly switch the `ISDS` package name were left with compatibility behavior until each script has an independent smoke test.
- `ISDS_original_backup/` was preserved and not made a runtime package owner.
- The original baseline code was not moved or adapted internally.
- Historical result JSON and PNG files were not regenerated or rewritten.

## Exact Commands

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps

python -m pytest -q
python -m isdsx --help
python experiments/run_baseline.py --config configs/baseline.yaml
python -m isdsx eval --config configs/baseline.yaml
python -m isdsx eval --config configs/baseline.yaml --candidate
python -m isdsx stage1 --config configs/final.yaml --seed 42
python -m isdsx stage2 --config configs/final.yaml --seeds 42 43 44 45 46 --folds 5
python -m isdsx experiment --config configs/final.yaml
```

## Review Conclusion

Stage 5 established explicit baseline/candidate boundaries, migrated candidate core and major infrastructure to responsibility packages, removed dynamic package switching from the primary engine/CLI path, added a package metadata and editable install surface, introduced reusable split/data/artifact boundaries, and preserved baseline source and historical results. Algorithm behavior was not redesigned. Remaining shims and standalone script migration are documented technical debt rather than unverified deletions.
