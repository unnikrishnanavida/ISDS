# ISDS-X Architecture Migration Audit

## Pre-migration baseline

- Repository state audited at current branch `feature/weighted-lcs-abstract-alignment`.
- Pre-refactor test baseline: 45 tests passed in 3.67 seconds.
- Dataset: `dataset/question.txt`, 1,731 rows, SHA-256 `896a67ef43e79a73f3c7c777a0077f64d89b518876f451b2f77af1a50174afa8`.
- The original `ISDS/` implementation and `ISDS_original_backup/` are byte-identical at the SHA-256 level for all original Python modules.
- The candidate implementation differs in DPMiner, Rule, SBPSO, Train, Utils, and also contains Objective and LocalSearch modules.
- No package or build metadata (`pyproject.toml`) is present. Installation relies on working-directory/import behavior and `requirements.txt`.

## Audit findings

### Baseline/candidate ambiguity

The project currently has four overlapping names:

- `ISDS/`: original baseline implementation.
- `ISDS_original_backup/`: exact archival copy of the baseline.
- `ISDS_X/ISDS/`: modified candidate implementation.
- `isdsx/`: shared infrastructure plus some algorithm-adjacent code.

The ambiguity is not only naming. The CLI can call `_activate_package()`, which changes `sys.path` and evicts `ISDS` modules from `sys.modules`. Some scripts and tests repeat this pattern independently. This is hidden global import-state mutation and is unsafe for library use and tests.

### Genuine duplication

1. `ISDS/` and `ISDS_original_backup/` duplicate the complete original implementation exactly. The backup is archival evidence, not runtime input.
2. Baseline and candidate DPMiner/Rule/SBPSO/Train/Utils share responsibilities, but their implementations intentionally differ. They should remain separate implementations behind explicit adapters, not be merged into one algorithm file.
3. Data loading is repeated across original utilities, candidate utilities, `engine.load_encoded()`, scripts, and Stage 1/Stage 2 runners.
4. Split helpers are repeated across `engine`, `experiment`, `stage1`, `stage2`, and standalone scripts.
5. Metrics and rule-statistics code are concentrated enough to be a stable `isdsx.evaluation` boundary.
6. Artifact metadata and JSON writing are repeated in `reproducibility.py`, `engine.py`, experiment runner modules, and CLI `_record()`.

### Circular dependency and coupling risks

No confirmed circular import was found in the direct Python imports, but the import graph has implementation-specific coupling:

- Candidate modules are reached as `ISDS_X.ISDS.*`, while shared modules also import `ISDS` dynamically.
- `DecisionSet` defaults to original `ISDS.utils` when no matcher is supplied.
- `rule_activation_features()` defaults to original `ISDS.utils.LCS` for all calls unless an explicit matcher is injected.
- `engine.load_encoded()` parses through whichever `ISDS` implementation is currently active in `sys.modules`.
- Showcase mining can switch between baseline/candidate utilities through package state.
- `weighted_fitness.py` is coupled to `ISDS_X.ISDS.objectives` and imports a self-match score that was not used by the audited experimental path.

These dependencies are ambiguous even where no cycle is raised by Python.

### Mixed responsibilities

- `cli.py` combines argument parsing, package activation, experiment dispatch, result persistence, and several algorithm-running helpers.
- `engine.py` combines loading, perturbation, splitting, training, prediction, metrics, Git metadata, and process execution helpers.
- `showcase.py` combines token representation, feature selection, mining, rule features, and classifier registry.
- `experiment.py` combines holdout orchestration, threshold tuning, training, plotting, CV, feature importance, explanation, and artifact output.
- `stage1.py` and `stage2.py` contain useful standalone experiment protocols but should depend on reusable data/split, metrics, artifact, and candidate/baseline adapters.

### Dead or provisional code

- `weighted_fitness.py` contains a post-hoc self-match proxy rather than a demonstrated discrimination objective and has no audited production caller.
- `ISDS_original_backup/` is not runtime-coupled and is maintained only as an archival copy.
- Several standalone scripts duplicate older comparison/holdout logic and are candidates for compatibility wrappers, not immediate deletion.
- `ISDS_X/experiments/run_*` and `scripts/showcase_*` contain overlapping runners whose behavior should be consolidated only after command-level smoke tests.

### Dependency and configuration findings

- `requirements.txt` is a pinned runtime/development set and no package metadata exists.
- `isdsx.config.load_config()` returns mutable dictionaries and validates only required values, with no typed configuration objects or resolved project paths.
- Baseline/candidate/Stage 1/Stage 2 run code use separate split and provenance implementations.
- Historical result directories are ignored by Git; run artifacts must remain unique and externally archival.

## Target boundary chosen

This migration will keep the repository proportional rather than creating every proposed target package. The implementation boundary will be:

```text
baseline/
    original_isds/       explicit re-exports/adapters over ISDS/ (no copied algorithms)

isdsx/
    core/                candidate DPMiner, Rule, SBPSO, Train, Objective, LocalSearch
    matching/            ordinary LCS, WeightedLCS, TF-IDF weight provider
    data/                loading and split helpers
    evaluation/          metrics, threshold selection, statistical summaries
    experiments/         Stage 1, Stage 2, existing runner coordination
    artifacts/           common JSON and run-directory provenance
    cli/                 argument parsing and command dispatch
    models/              DecisionSet and hybrid classifier registry
    legacy/               temporary compatibility adapters if required

ISDS/                    preserved original baseline package
ISDS_original_backup/    preserved baseline archive
ISDS_X/                  compatibility shim area until all imports/tests are migrated
```

Algorithm names will remain meaningful: `dpminer.py`, `rule.py`, `sbpso.py`, `train.py`, `objectives.py`, `localsearch.py`, `weighted_lcs.py`, `tfidf_weights.py`.

## Migration sequence

### Phase B: stable contracts and directories

- Add explicit baseline/candidate adapters.
- Add minimal Protocol contracts for rule miners, matchers, optimizers, and artifact writing.
- Define one core result and run-provenance data shape.
- Do not move algorithm files in this phase.

### Phase C: candidate core migration

- Move `ISDS_X/ISDS/{dpminer,rule,sbpso,train,objectives,localsearch,utils,GLOBAL_VAR}.py` under `isdsx/core/` and matching/model subpackages where ownership is clear.
- Preserve `ISDS_X/ISDS` through temporary compatibility imports, with a removal condition tied to test and script migration.
- Update candidate imports to explicit relative imports.

### Phase D: baseline isolation

- Keep `ISDS/` physically unchanged.
- Add `baseline/original_isds` adapters that re-export baseline modules rather than copying implementations.
- Remove dynamic package switching from experiment paths once both implementations can be imported simultaneously.

### Phase E: infrastructure migration

- Consolidate data loading/splits, metrics/thresholding, provenance/artifacts, and model registration.
- Convert CLI `_activate_package()` away from `sys.path`/`sys.modules` mutation.
- Leave standalone scripts runnable with compatibility dispatch until migrated commands cover them.

### Phase F: tests and docs

- Add import-boundary, baseline-independent, candidate-independent, artifact, and CLI smoke tests.
- Preserve historical result files unchanged.
- Update ARCHITECTURE, MODULE_RESPONSIBILITIES, README, and migration docs.

### Phase G: removal only after verification

- Remove no implementation until baseline and candidate CLI smoke tests, all tests, and independent import checks pass.
- `ISDS_original_backup/` remains unless a separate explicit archival policy is accepted.
- `ISDS_X/ISDS` compatibility is temporary and will be removed only after no source/test/script import remains.

## Stop conditions

- No baseline source edit is allowed for architectural convenience.
- No algorithm formula, tie-break policy, or optimizer update is changed during movement.
- Historical JSON/PNG artifacts are not rewritten.
- Any compatibility adapter must be tested as an import surface.
- Any migration phase fails the full suite or baseline/candidate smoke check: stop and repair before the next phase.

## Stage 5 completion status

Candidate algorithm core files have been moved into `isdsx/core/` as Git renames. Matching and model modules now live under `isdsx/matching/` and `isdsx/models/`. Configuration, metrics, and reproducibility live under `isdsx/core/` and `isdsx/evaluation/`; feature representations live under `isdsx/features/`; Engine and Stage 1/Stage 2 runners live under `isdsx/experiments/`; data and artifact helpers live under `isdsx/data/` and `isdsx/artifacts/`.

The original `ISDS/` package was not modified. `ISDS_original_backup/` remains unchanged. `baseline/original_isds/` is an adapter only. Compatibility shims remain under `ISDS_X/ISDS/` and legacy `isdsx/*.py` names for existing external and script imports.

CLI package activation no longer mutates `sys.path` or `sys.modules`. Candidate engine dispatch imports `isdsx.core`; baseline dispatch imports `ISDS`. Test conftests no longer shadow or insert candidate package paths. Shared CLI `_record()` writes timestamped files instead of overwriting fixed names.

No historical result file was intentionally migrated or rewritten. `eval_candidate_42.json` may have been replaced once by the pre-fix baseline/candidate smoke runner; future CLI recordings use unique names. Remaining work is standalone script migration and later removal of compatibility shims after external import usage is confirmed.
