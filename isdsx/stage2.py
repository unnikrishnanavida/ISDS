"""Leakage-safe, repeated-fold ISDS-X component ablations."""
from __future__ import annotations

import hashlib
import importlib
import json
import platform
import statistics
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from isdsx.config import load_config
from isdsx.engine import git_dirty, git_head
from isdsx.metrics import binary_classification_metrics
from isdsx.stage1 import make_stage1_split

ROOT = Path(__file__).resolve().parents[1]
REPEAT_SEEDS = (42, 43, 44, 45, 46)
METHOD_NAMES = (
    "A_original",
    "B_no_local_search",
    "C_local_search",
    "D_ordinary_lcs",
    "E_weighted_lcs",
    "F_binary_tokens_no_rules",
    "G_tfidf_tokens_no_rules",
    "H_pure_decision_set",
    "I_hybrid_no_rule_features",
    "J_hybrid_with_rule_features",
    "K_enhanced_objective",
    "L_no_sbpso",
)
ALIASES = {
    "D_ordinary_lcs": "B_no_local_search",
    "I_hybrid_no_rule_features": "F_binary_tokens_no_rules",
}
PAIRED_COMPARISONS = (
    ("A_original", "B_no_local_search"),
    ("B_no_local_search", "C_local_search"),
    ("D_ordinary_lcs", "E_weighted_lcs"),
    ("F_binary_tokens_no_rules", "G_tfidf_tokens_no_rules"),
    ("I_hybrid_no_rule_features", "J_hybrid_with_rule_features"),
    ("B_no_local_search", "K_enhanced_objective"),
    ("B_no_local_search", "L_no_sbpso"),
)


def stage2_development_indices(labels, seed: int = 42,
                               test_size: float = 0.15,
                               validation_fraction: float = 0.15) -> list[int]:
    """Return Stage 1 train+validation rows; never return final-holdout rows."""
    split = make_stage1_split(
        labels, seed=seed, test_size=test_size,
        validation_fraction=validation_fraction)
    return split["train"] + split["validation"]


class _OrdinaryMatcher:
    def __init__(self, utils_module):
        self._utils = utils_module

    def score(self, seq, pattern, precision=1.0, max_score=0.0):
        return self._utils.LCS(seq, pattern, precision, max_score)

    def detail(self, seq, pattern, precision=1.0):
        rows, cols = len(seq), len(pattern)
        dp = [[0] * (cols + 1) for _ in range(rows + 1)]
        for i in range(1, rows + 1):
            for j in range(1, cols + 1):
                if seq[i - 1] == pattern[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
        matched = []
        i, j = rows, cols
        while i and j:
            if seq[i - 1] == pattern[j - 1]:
                matched.append(seq[i - 1])
                i -= 1
                j -= 1
            elif dp[i - 1][j] >= dp[i][j - 1]:
                i -= 1
            else:
                j -= 1
        matched.reverse()
        pattern_weight = float(len(pattern))
        matched_weight = float(dp[rows][cols])
        normalized = matched_weight / pattern_weight if pattern_weight else 0.0
        return {
            "matched_weight": matched_weight,
            "pattern_weight": pattern_weight,
            "normalized_score": float(precision) * normalized,
            "matched_tokens": [str(token) for token in matched],
            "token_weights": {str(token): 1.0 for token in matched},
            "precision": float(precision),
        }


def _measure(callable_):
    tracemalloc.start()
    started = time.perf_counter()
    try:
        value = callable_()
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        return value, elapsed, int(peak)
    finally:
        tracemalloc.stop()


def _fit_candidate(train_module, X_train, y_train, *, params,
                   local_search=False, objective=None):
    sbpso_module = importlib.import_module("ISDS_X.ISDS.sbpso")
    original_run = sbpso_module.SBPSO.run
    optimizer_runs = []

    def traced_run(optimizer):
        initial = float(optimizer.g_best_value)
        result = original_run(optimizer)
        history = [float(value) for value in optimizer.gbest_value_hist]
        optimizer_runs.append({
            "iterations": len(history),
            "initial_best_fitness": initial,
            "final_best_fitness": float(optimizer.g_best_value),
            "best_fitness_history": history,
        })
        return result

    sbpso_module.SBPSO.run = traced_run
    try:
        if local_search or objective is not None:
            fit = train_module.fit_ex(
                X_train, y_train, k=params["k"], max_rule=params["max_rule"],
                particles=params["particles"], max_iter=params["max_iter"],
                c1=params["c1"], c2=params["c2"], c3=params["c3"],
                c4=params["c4"], seed=params["seed"], workers=1,
                objective=objective, use_local_search=local_search)
        else:
            fit = train_module.fit(
                X_train, y_train, k=params["k"], max_rule=params["max_rule"],
                particles=params["particles"], max_iter=params["max_iter"],
                c1=params["c1"], c2=params["c2"], c3=params["c3"],
                c4=params["c4"], seed=params["seed"], workers=1)
    finally:
        sbpso_module.SBPSO.run = original_run
    return fit, optimizer_runs


def _mine_without_sbpso(X_train, y_train, k, max_rule):
    from ISDS_X.ISDS.dpminer import DPMinier
    from ISDS_X.ISDS.utils import split_by_label

    rules = []
    for label in sorted(set(y_train)):
        positive, negative = split_by_label(X_train, y_train, label)
        rules.extend(DPMinier(positive, negative, label).run(k, max_rule))
    return rules


def _rule_quality(rules, sequences, targets, utils_module):
    if not rules:
        return {
            "rule_count": 0,
            "average_training_rule_precision": 0.0,
            "test_rule_coverage": 0.0,
            "mean_test_rule_precision": 0.0,
            "duplicate_patterns": 0,
            "mean_same_label_activation_jaccard": 0.0,
        }

    activations = []
    rule_precisions = []
    for rule in rules:
        covered = {index for index, seq in enumerate(sequences)
                   if utils_module.is_subseq(rule.pattern, seq)}
        activations.append(covered)
        if covered:
            correct = sum(targets[index] == rule.label for index in covered)
            rule_precisions.append(correct / len(covered))

    covered_rows = set().union(*activations) if activations else set()
    seen = set()
    duplicates = 0
    for rule in rules:
        key = (str(rule.label), tuple(rule.pattern))
        duplicates += key in seen
        seen.add(key)

    pairwise_overlap = []
    for left in range(len(rules)):
        for right in range(left + 1, len(rules)):
            if rules[left].label != rules[right].label:
                continue
            union = activations[left] | activations[right]
            if union:
                pairwise_overlap.append(
                    len(activations[left] & activations[right]) / len(union))

    return {
        "rule_count": len(rules),
        "average_training_rule_precision": float(np.mean(
            [getattr(rule, "precision", 0.0) for rule in rules])),
        "test_rule_coverage": len(covered_rows) / len(sequences) if sequences else 0.0,
        "mean_test_rule_precision": float(np.mean(rule_precisions))
        if rule_precisions else 0.0,
        "duplicate_patterns": int(duplicates),
        "mean_same_label_activation_jaccard": float(np.mean(pairwise_overlap))
        if pairwise_overlap else 0.0,
    }


def _evaluate_rules(name, rules, sequences, targets, labels, utils_module,
                    training_seconds, peak_bytes, optimizer_runs=None,
                    matcher=None, prediction_policy=None):
    from sklearn.metrics import confusion_matrix

    started = time.perf_counter()
    predictions = [utils_module.predict_seq(
        seq, rules, labels, matcher=matcher)[0] if matcher is not None
        else utils_module.predict_seq(seq, rules, labels)[0]
        for seq in sequences]
    inference_seconds = time.perf_counter() - started
    record = {
        "name": name,
        "predictions": predictions,
        "metrics": binary_classification_metrics(targets, predictions),
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=labels).tolist(),
        "training_seconds": training_seconds,
        "inference_seconds": inference_seconds,
        "peak_python_bytes": peak_bytes,
        "rule_quality": _rule_quality(rules, sequences, targets, utils_module),
        "optimizer_runs": optimizer_runs or [],
    }
    if prediction_policy:
        record["prediction_policy"] = prediction_policy
    return record


def _fit_random_forest(name, vectorizer, add_rules, X_train, y_train,
                       X_test, y_test, labels, rules, selector_k,
                       seed, candidate_utils, rule_training_seconds=0.0,
                       rule_peak_bytes=0):
    from isdsx.showcase import (rule_activation_features,
                                transform_token_features)

    def train_model():
        train_tokens, test_tokens = transform_token_features(
            X_train, y_train, X_test, vectorizer=vectorizer,
            selector_k=selector_k)
        if add_rules:
            matcher = _OrdinaryMatcher(candidate_utils)
            train_rules = rule_activation_features(
                X_train, rules, labels, matcher=matcher)
            test_rules = rule_activation_features(
                X_test, rules, labels, matcher=matcher)
            train_matrix = np.hstack([train_tokens, train_rules])
            test_matrix = np.hstack([test_tokens, test_rules])
        else:
            train_matrix, test_matrix = train_tokens, test_tokens
        classifier = RandomForestClassifier(
            n_estimators=200, random_state=seed)
        classifier.fit(train_matrix, y_train)
        return classifier, test_matrix

    (classifier, test_matrix), training_seconds, peak_bytes = _measure(train_model)
    started = time.perf_counter()
    predictions = classifier.predict(test_matrix).tolist()
    inference_seconds = time.perf_counter() - started
    return {
        "name": name,
        "predictions": predictions,
        "metrics": binary_classification_metrics(y_test, predictions),
        "confusion_matrix": __import__("sklearn.metrics", fromlist=["confusion_matrix"])
        .confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "training_seconds": training_seconds + (rule_training_seconds if add_rules else 0.0),
        "inference_seconds": inference_seconds,
        "peak_python_bytes": max(peak_bytes, rule_peak_bytes) if add_rules else peak_bytes,
        "rule_quality": _rule_quality(
            rules if add_rules else [], X_test, y_test, candidate_utils),
        "classifier": "RandomForestClassifier",
        "classifier_parameters": {"n_estimators": 200,
                                   "random_state": seed},
        "features": {"token_vectorizer": vectorizer,
                     "rule_activation_features": add_rules,
                     "feature_count": int(test_matrix.shape[1])},
        "decision_threshold": 0.5,
    }


def _fold_metrics(record):
    return record["metrics"]


def _mean_std(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"mean": None, "std": None, "min": None, "max": None}
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _paired_statistics(per_repeat, left, right, field):
    left_values = [entry[field] for entry in per_repeat[left]
                   if entry.get(field) is not None]
    right_values = [entry[field] for entry in per_repeat[right]
                    if entry.get(field) is not None]
    if len(left_values) != len(right_values) or len(left_values) < 2:
        return {"n_paired_repeats": min(len(left_values), len(right_values)),
                "status": "insufficient paired repeats"}
    differences = [a - b for a, b in zip(left_values, right_values)]
    try:
        from scipy.stats import wilcoxon
        test = wilcoxon(left_values, right_values, zero_method="wilcox",
                        alternative="two-sided", method="exact")
        p_value = float(test.pvalue)
        statistic = float(test.statistic)
        status = "computed; low power with five repeats"
    except ValueError:
        p_value = None
        statistic = None
        status = "all paired differences are zero or test undefined"
    return {
        "n_paired_repeats": len(differences),
        "mean_paired_difference": float(statistics.mean(differences)),
        "median_paired_difference": float(statistics.median(differences)),
        "wilcoxon_statistic": statistic,
        "wilcoxon_p_value": p_value,
        "status": status,
    }


def _save_charts(output_dir, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    method_order = [name for name in METHOD_NAMES if name not in ALIASES]
    labels = [name.split("_", 1)[1].replace("_", "\n")
              for name in method_order]
    for metric, filename, title in (
        ("accuracy", "performance_accuracy.png", "Stage 2 Accuracy"),
        ("f1_macro", "performance_macro_f1.png", "Stage 2 Macro F1"),
    ):
        means = [summaries[name][metric]["mean"] for name in method_order]
        errors = [summaries[name][metric]["std"] for name in method_order]
        fig, ax = plt.subplots(figsize=(13, 5))
        ax.bar(range(len(method_order)), means, yerr=errors, capsize=3)
        ax.set_xticks(range(len(method_order)), labels, rotation=0, fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel(metric.replace("_", " "))
        ax.set_title(title + " (mean +/- SD across five repeats)")
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)

    timing_methods = [name for name in method_order
                 if summaries[name]["mean_training_seconds_per_fold"]["mean"] is not None]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(range(len(timing_methods)),
            [summaries[name]["mean_training_seconds_per_fold"]["mean"]
            for name in timing_methods])
    ax.set_xticks(range(len(timing_methods)),
                  [name.split("_", 1)[1].replace("_", "\n")
                   for name in timing_methods], fontsize=8)
    ax.set_ylabel("Mean training seconds per fold")
    ax.set_title("Stage 2 Training Cost")
    fig.tight_layout()
    fig.savefig(output_dir / "training_cost.png", dpi=160)
    plt.close(fig)


def run_stage2_ablation(config_path: str | Path | None = None,
                        seeds: tuple[int, ...] = REPEAT_SEEDS,
                        n_splits: int = 5) -> dict[str, Any]:
    """Run repeated paired CV strictly within the Stage 1 development pool."""
    from ISDS import train as original_train
    from ISDS import utils as original_utils
    from ISDS_X.ISDS import train as candidate_train
    from ISDS_X.ISDS import utils as candidate_utils
    from isdsx.decision_set import DecisionSet
    from isdsx.tfidf_weights import TfidfWeights
    from isdsx.weighted_lcs import make_weighted_lcs

    config_path = Path(config_path or ROOT / "configs" / "final.yaml")
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = load_config(config_path)
    data_path = ROOT / config["data"]["filepath"]
    sequences, targets, itemset, _ = original_utils.datainput(str(data_path))
    development_indices = stage2_development_indices(
        targets, seed=int(config["experiment"]["seed"]),
        test_size=float(config["data"].get("test_size", 0.15)),
        validation_fraction=0.15)
    # Do not index or use the Stage 1 final-test rows beyond constructing this pool.
    development = [sequences[index] for index in development_indices]
    development_labels = [targets[index] for index in development_indices]
    labels = sorted(set(development_labels))
    mining = config["mining"]
    optimization = config["optimization"]
    params = {
        "k": int(mining["k"]),
        "max_rule": int(mining["max_rule"]),
        "particles": int(optimization.get("particles", 20)),
        "max_iter": int(optimization.get("max_iter", 100)),
        "c1": float(optimization.get("c1", 1)),
        "c2": float(optimization.get("c2", 1)),
        "c3": float(optimization.get("c3", 1)),
        "c4": float(optimization.get("c4", 1)),
        "seed": 0,
    }
    selector_k = int(config.get("model", {}).get("selector_k", 800))
    fold_records = []
    per_repeat = {name: [] for name in METHOD_NAMES if name not in ALIASES}
    per_example = []

    for repeat_seed in seeds:
        splitter = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=int(repeat_seed))
        repeat_predictions = {
            name: [None] * len(development)
            for name in per_repeat
        }
        repeat_truth = [None] * len(development)
        repeat_indices = []

        for fold_index, (train_local, test_local) in enumerate(
                splitter.split(development, development_labels)):
            X_train = [development[index] for index in train_local]
            y_train = [development_labels[index] for index in train_local]
            X_test = [development[index] for index in test_local]
            y_test = [development_labels[index] for index in test_local]
            fold_seed = int(repeat_seed) * 100 + fold_index
            params["seed"] = fold_seed
            fold_methods = {}
            optimizer_diagnostics = {}

            def fit_original():
                from isdsx.reproducibility import set_seed
                set_seed(fold_seed)
                return original_train.fit(
                    X_train, y_train, k=params["k"],
                    max_rule=params["max_rule"])

            (original_rules, original_seconds,
             original_peak) = _measure(fit_original)
            fold_methods["A_original"] = _evaluate_rules(
                "A_original", original_rules, X_test, y_test, labels,
                original_utils, original_seconds, original_peak,
                prediction_policy="original global predict_seq; optimizer seed fixed internally")

            base_fit, base_seconds, base_peak = _measure(
                lambda: _fit_candidate(candidate_train, X_train, y_train,
                                       params=params))
            base_rules, optimizer_diagnostics["B_no_local_search"] = base_fit
            fold_methods["B_no_local_search"] = _evaluate_rules(
                "B_no_local_search", base_rules, X_test, y_test, labels,
                candidate_utils, base_seconds, base_peak,
                optimizer_diagnostics["B_no_local_search"],
                prediction_policy="candidate global predict_seq; ordinary LCS")

            local_fit, local_seconds, local_peak = _measure(
                lambda: _fit_candidate(candidate_train, X_train, y_train,
                                       params=params, local_search=True))
            local_rules, optimizer_diagnostics["C_local_search"] = local_fit
            fold_methods["C_local_search"] = _evaluate_rules(
                "C_local_search", local_rules, X_test, y_test, labels,
                candidate_utils, local_seconds, local_peak,
                optimizer_diagnostics["C_local_search"],
                prediction_policy="candidate global predict_seq; default fitness plus local search")

            ordinary_predictions = fold_methods["B_no_local_search"]["predictions"]
            fold_methods["D_ordinary_lcs"] = {
                "alias_of": "B_no_local_search",
                "reason": "same rules and ordinary-LCS global prediction policy",
            }
            weights, weight_fit_seconds, weight_peak = _measure(
                lambda: TfidfWeights().fit(X_train))
            weighted_matcher = make_weighted_lcs(
                weights.token_weights(), default_weight=weights.default_weight)
            weighted_record = _evaluate_rules(
                "E_weighted_lcs", base_rules, X_test, y_test, labels,
                candidate_utils, base_seconds + weight_fit_seconds,
                base_peak + weight_peak,
                matcher=weighted_matcher.score,
                prediction_policy="same B rules, weighted LCS with train-fold IDF")
            weighted_record["weight_fit_samples"] = len(X_train)
            weighted_record["scorer_disagreement_vs_ordinary"] = float(np.mean(
                np.asarray(weighted_record["predictions"]) !=
                np.asarray(ordinary_predictions)))
            fold_methods["E_weighted_lcs"] = weighted_record

            matcher = _OrdinaryMatcher(candidate_utils)
            decision_set = DecisionSet(base_rules, labels, matcher=matcher)
            start = time.perf_counter()
            decision_predictions = decision_set.predict(X_test)
            decision_seconds = time.perf_counter() - start
            decision_record = _evaluate_rules(
                "H_pure_decision_set", base_rules, X_test, y_test, labels,
                candidate_utils, base_seconds, base_peak,
                prediction_policy="best ordinary-LCS score per class")
            decision_record["predictions"] = decision_predictions
            decision_record["metrics"] = binary_classification_metrics(
                y_test, decision_predictions)
            decision_record["inference_seconds"] = decision_seconds
            decision_record["example_explanation"] = decision_set.explain(
                X_test[0], top_n=5) if X_test else None
            fold_methods["H_pure_decision_set"] = decision_record

            def mine_only():
                return _mine_without_sbpso(
                    X_train, y_train, params["k"], params["max_rule"])

            (unoptimized_rules, mine_seconds,
             mine_peak) = _measure(mine_only)
            fold_methods["L_no_sbpso"] = _evaluate_rules(
                "L_no_sbpso", unoptimized_rules, X_test, y_test, labels,
                candidate_utils, mine_seconds, mine_peak,
                prediction_policy="candidate DPMiner rules without SBPSO selection")

            from ISDS_X.ISDS.objectives import make_objective
            enhanced_objective = make_objective(
                alpha=1.0, beta=0.3, gamma=0.1,
                lambda_c=0.33, mu=0.05)
            enhanced_fit, enhanced_seconds, enhanced_peak = _measure(
                lambda: _fit_candidate(candidate_train, X_train, y_train,
                                       params=params,
                                       objective=enhanced_objective))
            enhanced_rules, optimizer_diagnostics["K_enhanced_objective"] = (
                enhanced_fit)
            fold_methods["K_enhanced_objective"] = _evaluate_rules(
                "K_enhanced_objective", enhanced_rules, X_test, y_test,
                labels, candidate_utils, enhanced_seconds, enhanced_peak,
                optimizer_diagnostics["K_enhanced_objective"],
                prediction_policy="same SBPSO with predeclared multi-objective fitness")

            rf_specs = (
                ("F_binary_tokens_no_rules", "binary", False),
                ("G_tfidf_tokens_no_rules", "tfidf", False),
                ("J_hybrid_with_rule_features", "binary", True),
            )
            for method_name, vectorizer, add_rules in rf_specs:
                fold_methods[method_name] = _fit_random_forest(
                    method_name, vectorizer, add_rules,
                    X_train, y_train, X_test, y_test, labels,
                    base_rules, selector_k, fold_seed, candidate_utils,
                    rule_training_seconds=base_seconds,
                    rule_peak_bytes=base_peak)
            fold_methods["I_hybrid_no_rule_features"] = {
                "alias_of": "F_binary_tokens_no_rules",
                "reason": "binary-token hybrid without rule features is F",
            }

            fold_methods["D_ordinary_lcs"]["predictions_ref"] = "B_no_local_search"
            fold_methods["I_hybrid_no_rule_features"]["predictions_ref"] = (
                "F_binary_tokens_no_rules")
            mapped_indices = [int(development_indices[index])
                              for index in test_local]
            for offset, local_index in enumerate(test_local):
                repeat_truth[int(local_index)] = y_test[offset]
            per_example_fold = []
            for offset, (local_index, dataset_index) in enumerate(
                    zip(test_local, mapped_indices)):
                row_predictions = {}
                for name, result in fold_methods.items():
                    reference = result.get("alias_of")
                    prediction_name = reference or name
                    if prediction_name in fold_methods:
                        prediction = fold_methods[prediction_name]["predictions"]
                    else:
                        prediction = repeat_predictions[prediction_name]
                    if isinstance(prediction, list):
                        row_predictions[name] = prediction[offset]
                for name, result in fold_methods.items():
                    if name in repeat_predictions and "predictions" in result:
                        repeat_predictions[name][local_index] = result["predictions"][offset]
                per_example_fold.append({
                    "repeat_seed": int(repeat_seed),
                    "fold": fold_index,
                    "dataset_index": dataset_index,
                    "y_true": y_test[offset],
                    "predictions": row_predictions,
                })
            per_example.extend(per_example_fold)
            fold_records.append({
                "repeat_seed": int(repeat_seed),
                "fold": fold_index,
                "train_size": len(train_local),
                "test_size": len(test_local),
                "dataset_test_indices": mapped_indices,
                "methods": fold_methods,
                "optimizer_diagnostics": optimizer_diagnostics,
            })

        if any(value is None for value in repeat_truth):
            raise RuntimeError(f"repeat {repeat_seed} did not produce complete OOF truth")
        for method_name, predictions in repeat_predictions.items():
            if any(value is None for value in predictions):
                raise RuntimeError(
                    f"repeat {repeat_seed} missing predictions for {method_name}")
            metrics = binary_classification_metrics(repeat_truth, predictions)
            method_folds = [record["methods"].get(method_name)
                            for record in fold_records
                            if record["repeat_seed"] == int(repeat_seed)]
            method_folds = [record for record in method_folds if record]
            per_repeat[method_name].append({
                **metrics,
                "mean_training_seconds_per_fold": float(np.mean(
                    [record["training_seconds"] for record in method_folds])),
                "mean_inference_seconds_per_fold": float(np.mean(
                    [record["inference_seconds"] for record in method_folds])),
                "mean_peak_python_bytes": float(np.mean(
                    [record["peak_python_bytes"] for record in method_folds])),
                "mean_rule_count": float(np.mean(
                    [record["rule_quality"]["rule_count"]
                     for record in method_folds])),
                "mean_rule_coverage": float(np.mean(
                    [record["rule_quality"]["test_rule_coverage"]
                     for record in method_folds])),
                "mean_test_rule_precision": float(np.mean(
                    [record["rule_quality"]["mean_test_rule_precision"]
                     for record in method_folds])),
                "mean_duplicate_patterns": float(np.mean(
                    [record["rule_quality"]["duplicate_patterns"]
                     for record in method_folds])),
                "mean_same_label_jaccard": float(np.mean(
                    [record["rule_quality"]["mean_same_label_activation_jaccard"]
                     for record in method_folds])),
            })

    summaries = {}
    for method_name, repeats in per_repeat.items():
        fields = (
            "accuracy", "precision_macro", "recall_macro", "f1_macro",
            "f1_weighted", "mcc", "balanced_accuracy",
            "mean_training_seconds_per_fold",
            "mean_inference_seconds_per_fold", "mean_peak_python_bytes",
            "mean_rule_count", "mean_rule_coverage",
            "mean_test_rule_precision", "mean_duplicate_patterns",
            "mean_same_label_jaccard",
        )
        summaries[method_name] = {
            field: _mean_std([row.get(field) for row in repeats])
            for field in fields
        }
        summaries[method_name]["per_repeat"] = repeats
    for alias, reference in ALIASES.items():
        summaries[alias] = {"alias_of": reference,
                            "metrics_equal_by_design": True}

    statistical_tests = {}
    for left, right in PAIRED_COMPARISONS:
        actual_left = ALIASES.get(left, left)
        actual_right = ALIASES.get(right, right)
        statistical_tests[f"{left}_vs_{right}"] = {
            metric: _paired_statistics(per_repeat, actual_left, actual_right, metric)
            for metric in ("accuracy", "f1_macro", "mcc")
        }

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = ROOT / "results" / "ablation" / "stage2" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    _save_charts(output_dir, summaries)
    dataset_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
    import scipy
    import sklearn
    result = {
        "experiment": "stage2_component_ablation",
        "run_id": run_id,
        "source": {"git_commit": git_head(), "git_dirty": git_dirty()},
        "environment": {"python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__},
        "dataset": {"path": str(data_path.relative_to(ROOT)),
                    "sha256": dataset_hash,
                    "total_samples": len(sequences),
                    "development_samples": len(development_indices),
                    "final_holdout_indices_excluded": True},
        "protocol": {
            "design": "five repeated stratified five-fold CV within Stage 1 development pool",
            "repeat_seeds": [int(seed) for seed in seeds],
            "folds_per_repeat": n_splits,
            "preprocessing_fit_within_training_fold": True,
            "tfidf_fit_within_training_fold": True,
            "threshold_policy": "RandomForest default predict at 0.50; no threshold tuning",
            "test_set_used_for_tuning": False,
            "candidate_particles": params["particles"],
            "candidate_max_iter": params["max_iter"],
            "candidate_workers": 1,
            "enhanced_objective": {
                "alpha": 1.0, "beta": 0.3, "gamma": 0.1,
                "lambda_c": 0.33, "mu": 0.05},
            "random_forest": {"n_estimators": 200},
            "memory_measurement": "tracemalloc peak Python allocations; excludes native allocations and child processes",
            "original_optimizer_seed": "hardcoded internally; repeat seed cannot control original SBPSO",
            "dpm_rule_cap": "candidate run loop may return max_rule + 1; actual counts are recorded",
            "aliases": ALIASES,
        },
        "fold_records": fold_records,
        "summaries": summaries,
        "paired_wilcoxon": statistical_tests,
        "per_example_predictions": per_example,
        "charts": ["performance_accuracy.png", "performance_macro_f1.png",
                   "training_cost.png"],
    }
    result_path = output_dir / "stage2_results.json"
    result["output_dir"] = str(output_dir.relative_to(ROOT))
    result_path.write_text(json.dumps(result, indent=2, default=str),
                           encoding="utf-8")
    (output_dir / "per_example_predictions.json").write_text(
        json.dumps(per_example, indent=2, default=str), encoding="utf-8")
    return result


def run_stage2_cli(args) -> int:
    result = run_stage2_ablation(
        config_path=args.config,
        seeds=tuple(args.seeds),
        n_splits=args.folds)
    print(f"Stage 2 outputs: {result['output_dir']}")
    for name in METHOD_NAMES:
        summary = result["summaries"][name]
        if "alias_of" in summary:
            print(f"{name}: alias of {summary['alias_of']}")
            continue
        accuracy = summary["accuracy"]
        macro_f1 = summary["f1_macro"]
        print(f"{name}: accuracy={accuracy['mean']:.4f} +/- {accuracy['std']:.4f}, "
              f"macro_f1={macro_f1['mean']:.4f} +/- {macro_f1['std']:.4f}")
    return 0