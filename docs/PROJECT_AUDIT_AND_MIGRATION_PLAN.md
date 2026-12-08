# ISDS-X Repository Audit and Migration Plan

## Audit Scope and Snapshot

Audited the tracked source tree at commit `b01dd44f5f2b825f501ac42159a1116ef0b6afb7` (2026-08-20). The working tree was clean before this report was added. The audit covered package/file inventory, Python import references, project metadata, core algorithm implementations, evaluation code, configuration, tests, dataset identity, result artifacts, and the historical showcase revision.

The repository includes a local Python 3.13.15 environment matching the pinned dependency set. Under that interpreter, `pytest -q` completed with **38 passed** in 95.97 seconds. The system Python 3.11.9 environment is incomplete (`tqdm` missing), so it cannot collect the full suite.

## Current Architecture

```text
example.py, experiments/run_baseline.py
  -> ISDS/                         Original algorithm and default baseline API

ISDS_original_backup/
  -> byte-identical copy of all seven Python files in ISDS/

ISDS_X/experiments, ISDS_X/tests
  -> ISDS_X/ISDS/                  Candidate implementation; imported either
                                   as ISDS_X.ISDS or by changing sys.path

isdsx/
  -> configuration, CLI, experiment engine, metrics, reporting, feature
     selection, showcase, DecisionSet, TF-IDF weights, Weighted LCS, API,
     statistics, profiling, scalability, and experiment orchestration

configs/, dataset/, results/, docs/, scripts/, tests/
  -> shared configuration, one 1,731-row dataset, generated outputs,
     documentation, runnable tools, and the root test suite
```

`isdsx` is the natural public project namespace, but the algorithm candidates are not actually housed there yet. Candidate selection depends on a mixture of `ISDS_X.ISDS` imports and `sys.path` manipulation; other helpers import root `ISDS` directly. This makes import resolution context-sensitive and leaves `ISDS_X/ISDS` and `ISDS_original_backup/` as confusing siblings.

### Dependency Map

| Consumer | Main dependencies | Role / boundary |
|---|---|---|
| `example.py`, `experiments/run_baseline.py` | `ISDS.train`, `ISDS.utils`, `isdsx.config`, `isdsx.reproducibility`, `isdsx.logging` | Original ISDS baseline entry points |
| `ISDS.train` | `ISDS.dpminer`, `ISDS.sbpso`, `ISDS.rule`, `ISDS.utils`, `GLOBAL_VAR` | Baseline mining, selection, and orchestration |
| `ISDS_X/ISDS.train` | sibling candidate algorithm modules | Extended mining/optimization; used by candidate experiment scripts |
| `isdsx.cli`, `engine`, `ablation`, `compare`, `hpo` | `ISDS` plus `ISDS_X.ISDS`, `config`, `metrics`, `reproducibility` | Baseline/candidate dispatch and shared experiment recording |
| `isdsx.showcase` | scikit-learn, `isdsx.features`, `isdsx.metrics`, candidate `DPMinier`/`utils` | Token and rule-feature classifiers |
| `isdsx.experiment` | showcase, config, metrics, `TfidfWeights`, `WeightedLCS` | Final holdout workflow and result writing |
| `isdsx.decision_set`, `isdsx.explain`, `isdsx.api` | root `ISDS.utils` unless a matcher is passed | Rule-only prediction/explanations |
| root `tests/` | `isdsx` and root `ISDS` | General utilities, showcase, and weighted-LCS checks |
| `ISDS_X/tests/` | candidate `ISDS` via test path setup | Candidate core, determinism, objective checks |

No direct circular import was observed in the inspected dependency paths. The principal architectural risk is ambiguous package resolution, not a confirmed circular import.

## Audit Findings

### Naming, Duplication, and Packaging

- `ISDS/` and `ISDS_original_backup/` are byte-identical across `dpminer.py`, `GLOBAL_VAR.py`, `rule.py`, `sbpso.py`, `train.py`, `utils.py`, and `__init__.py`. Root imports use `ISDS`; no Python imports reference `ISDS_original_backup`.
- `ISDS_X/ISDS/` is a distinct, modified candidate and must not be conflated with either original copy.
- `isdsx/` is the broad experiment/tooling package, not the current home of the candidate algorithm core.
- There is no `pyproject.toml`; installation as a package is not defined. The root README still recommends Python 3.7, while requirements and the verified local environment target Python 3.13.
- `results/` contains useful records but is ignored by Git. Result files therefore do not travel with the audited commit; provenance metadata is incomplete for some snapshots.
- No files are recommended for immediate removal or merging. The backup is redundant, but deleting/moving it before the candidate import migration and archive policy are agreed would add risk without improving runtime behavior.

### Algorithm and Workflow Review

- **DPMiner:** The candidate uses deterministic ordering, subsequence coverage, a cache, and a fallback `nextentries`. Relative-risk ranking is a ratio of positive-class support to negative-class support. Top-k boundary ties and pruning assumptions need dedicated comparison tests. `run()` loops while `len(_results) <= max_rule`, allowing one more rule than the parameter name implies.
- **Rule generation:** Per-rule TP/FP, precision, recall, specificity, and guarded MCC are computed from class coverage. Rule filtering is sequential covering; no explicit cross-class duplicate elimination is present. Coverage and precision are training-set quantities and should not be presented as held-out performance.
- **SBPSO:** The candidate uses local RNG state and ordered sampling, and copies personal-best sets. Its `particles` parameter in `train.fit()` does not control swarm size: the task initializes the swarm with `len(rules)`. The default objective remains the original MCC/complexity score. Adaptive behavior and the changed p-best/g-best semantics need independent result comparisons before any superiority claim.
- **Objectives:** `make_objective()` accepts configurable MCC, coverage, confidence, complexity, redundancy, and specificity settings, but its returned closure calls `_score()` without forwarding any of those arguments. Consequently the requested weights and `include_coverage` option currently have no effect. Existing tests do not expose this because their coverage assertion also passes under the default score.
- **Local search:** The bit-flip hill climber accepts only strict improvements and has a round limit. It builds a precision-sorted removal list but iterates the unsorted set instead. `fit_ex()` only runs it when both `use_local_search=True` and a custom objective are supplied, so enabling local search with the default objective silently does nothing.
- **TF-IDF weights:** `TfidfWeights` fits vocabulary/IDF values on the supplied documents and maps unknown tokens to a default weight. The final workflow fits it on train plus validation, not test, as intended. It is normalized IDF weighting rather than per-occurrence TF-IDF weighting. Re-fitting an instance does not clear old token entries.
- **Weighted LCS:** The recurrence respects order and weights each match; score normalization is by the pattern weight and handles empty inputs. Runtime and memory are both O(sequence length × pattern length), because the implementation retains the full DP table to reconstruct matched tokens. Weight values are not explicitly validated for finiteness/non-negativity.
- **Decision Set:** It chooses the maximum rule score per class, with deterministic tie behavior from label order. An injected matcher is supported; otherwise it imports root `ISDS.utils`, regardless of candidate selection. Unmatched inputs fall back to the first label in `label_set`.
- **Hybrid showcase:** Token vectorization/selection and rule mining are trained from the passed training data. The hybrid Random Forest must be reported separately from the pure Decision Set; its accuracy is not a Weighted-LCS-only result. `fit_hybrid()` does not expose a weighted matcher and its rule activation path defaults to ordinary LCS. The separate final experiment can inject a weighted matcher.
- **Weighted fitness:** `weighted_fitness_factory()` adds a self-match score. A rule matched against its own pattern gets a normalized score of 1 for any valid matcher, so the bonus is effectively precision-based and does not measure discrimination or align SBPSO with prediction behavior. No production caller was found in the audited code path.

### Accuracy and Artifact Validation

- Dataset: `dataset/question.txt`, 1,731 rows; SHA-256 `896a67ef43e79a73f3c7c777a0077f64d89b518876f451b2f77af1a50174afa8`, matching the showcase manifest. The manifest reports two classes (896/835), 3,612 unique tokens, and 41 duplicate records.
- The current `results/final/experiment.json` names commit `b01dd44`, seed 42, splits 1,250/221/260, threshold 0.40, and the same dataset SHA. `final_metrics.json` records accuracy 0.961538..., macro precision 0.961340..., macro recall/balanced accuracy 0.961778..., macro F1 0.961502..., weighted precision 0.961671..., and MCC 0.923118.... At 260 examples, that accuracy implies 250 correct and 10 incorrect.
- At audited commit `b01dd44`, the final experiment had two threshold defects: its validation loop evaluated the previous `best_t` rather than the candidate `t`, and final predictions used `clf_final.predict()` instead of applying the selected threshold to probabilities. The recorded threshold therefore was not the decision rule used for the reported final predictions. Both defects have been corrected in the current working tree.
- The saved current metrics do not include test labels, predictions, weighted F1, a numeric confusion matrix, or a classification report. A plot exists, but it cannot replace the missing prediction-level record for independent metric verification.
- The 96.54% record is a separate historical showcase: `results/showcase/final_holdout.json` records threshold 0.50 and 251/260 implied correct predictions. Its documented source is commit `44dd9e1`; that commit exists and its `scripts/showcase_part2_final.py` correctly chooses a threshold from validation probabilities and applies it to final probabilities. The artifact itself is ignored/untracked and not present in that commit. Both records have the same dataset hash and split sizes, but they are different source/result snapshots and must remain separately labelled. A clean rerun is still needed to establish an exact causal attribution for the one-prediction difference.
- **Corrected rerun (2026-12-08):** run directory `results/final/runs/20261208T060948523349Z/`, source base `b01dd44` with `git_dirty=true`, seed 42, train/validation/test sizes 1,250/221/260, dataset SHA above, `k=500`, `max_rule=20`, Random Forest, weighted LCS enabled, and threshold candidates `[0.40, 0.45, 0.50, 0.55, 0.60]`. Validation selected 0.55. Test metrics: accuracy **0.9576923** (249 correct, 11 incorrect), macro precision **0.9589286**, macro recall/balanced accuracy **0.9568889**, macro F1 **0.9575510**, weighted F1 **0.9576452**, MCC **0.9158152**. Confusion matrix (labels 0, 1): `[[132, 3], [8, 117]]`. The prediction-level record was independently recomputed; every saved metric matched. A second same-seed execution produced identical metrics. These are results from the corrected working tree, not a reproduction of either historical artifact.
- Threshold selection and application now use the same matcher family: validation TF-IDF weights fit on training data, then final weights fit on train plus validation; neither fit uses test sequences. The final run stores labels, predictions, a numeric confusion matrix, a classification report, weighted F1, and correct/incorrect counts in a unique run directory, leaving both historical result records untouched.
- `isdsx.experiment` still runs an additional full-dataset cross-validation comparison after the holdout evaluation. That analysis does not feed back into the final model or threshold, but it should ultimately be a separate command to keep the one-time holdout boundary easy to audit.

### Changes Made After Audit

- `ISDS_X/ISDS/objectives.py`: pass configured MCC, coverage, confidence, complexity, redundancy, and specificity settings into the scoring function.
- `isdsx/experiment.py` and `isdsx/engine.py`: fix validation threshold selection/application, align weighted feature generation, record a dirty-tree indicator and effective config, save prediction-level test evidence, and write each run to a unique directory.
- `isdsx/metrics.py`: add weighted F1.
- Tests: add regression coverage for objective weights and validation threshold selection.
- Full suite after these changes: **40 passed, 0 failed, 0 skipped** (1.52 seconds, Python 3.13.15 with BLAS threads capped at one).

## Proposed Migration Plan

Do not perform a mass move or delete files as the first change. Use small stages with import and behavior checks after each stage:

1. **Correctness and provenance:** Objective forwarding, weight-sensitive tests, threshold selection/application, prediction-level test outputs, and run metadata are complete. Separating full-dataset CV from the final holdout command remains open. Preserve old result snapshots unchanged and label the 96.54% record historical.
2. **Freeze the baseline:** Keep one canonical original implementation under `baseline/original_isds/` after import references and commands are updated. Retain the current duplicate as a documented archive until all baseline checks pass; then remove only the redundant exact copy in a dedicated change, preserving the original source in Git history and the canonical baseline package.
3. **Move candidate core:** Migrate `ISDS_X/ISDS` modules into `isdsx/core/` without changing algorithm filenames. Update all experiments/tests to explicit imports; eliminate `sys.path` mutation and package-name shadowing. Keep `isdsx` as the public package and API facade.
4. **Organize the current top-level tools by responsibility:** Add focused `matching`, `features`, `models`, `evaluation`, and `reproducibility` subpackages only where an ownership boundary is clear. Preserve public imports with a documented, time-limited compatibility window if necessary.
5. **Packaging and documentation:** Add `pyproject.toml`, correct Python/dependency instructions, document the baseline/candidate distinction, and state which outputs are tracked versus generated. Make a removal list only after import/test evidence confirms each move.
6. **Verification gates:** At every stage run targeted tests, full tests, import checks, and same-split baseline/candidate checks. Run multi-seed, ablation, robustness, profiling, and statistical comparisons only after the experiment paths and held-out evaluation contract are corrected. Do not claim unsupported improvements or significance.

### Migration Disposition

No source files were moved, renamed, merged, or deleted. The proposed destinations are the target architecture in the project request, with `isdsx` retained as the primary namespace and `baseline/original_isds` as the single canonical baseline. The active root `ISDS/` and candidate `ISDS_X/ISDS/` should remain in place until their import migration has direct test coverage.