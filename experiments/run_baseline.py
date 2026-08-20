from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from isdsx.config import load_config
from isdsx.reproducibility import set_seed

_DEFAULT_CONFIG_PATH = ROOT_DIR / "configs" / "baseline.yaml"
_CONFIG = load_config(_DEFAULT_CONFIG_PATH)
_SEED = int(_CONFIG["experiment"]["seed"])
set_seed(_SEED)

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef

from ISDS.train import fit
from ISDS.utils import datainput, predict_seq
from isdsx.logging import ExperimentLogger
from isdsx.reproducibility import build_result_record, save_json_record


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "baseline.yaml"


def run_baseline(config_path: str | Path | None = None) -> Dict[str, Any]:
    use_default_config = config_path is None or str(config_path) == str(_DEFAULT_CONFIG_PATH)
    config = _CONFIG if use_default_config else load_config(config_path)

    root_dir = Path(__file__).resolve().parents[1]
    results_dir = root_dir / config["output"]["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    logger = ExperimentLogger("baseline", log_dir=results_dir)
    logger.log_start()
    logger.log_event("config_loaded", path=str(config_path or _DEFAULT_CONFIG_PATH), seed=config["experiment"]["seed"])

    data_path = root_dir / config["data"]["filepath"]
    logger.log_phase("data_loading", data_path=str(data_path))
    db, labels, itemset, _ = datainput(str(data_path))
    labels_set = sorted(set(labels))
    char_to_index = {char: idx + 1 for idx, char in enumerate(itemset)}
    encoded_db = [[char_to_index.get(char, -1) for char in seq] for seq in db]

    seed = _SEED if use_default_config else int(config["experiment"]["seed"])
    logger.log_phase("split", samples=len(encoded_db), labels=len(labels_set), test_size=config["data"]["test_size"])
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        encoded_db,
        labels,
        test_size=float(config["data"]["test_size"]),
        random_state=seed,
    )

    started = time.perf_counter()
    logger.log_phase("fit_start", training_samples=len(X_train), test_samples=len(X_test))
    rules = fit(
        X_train,
        y_train,
        k=int(config["mining"]["k"]),
        max_rule=int(config["mining"]["max_rule"]),
    )
    logger.log_phase("fit_end", rule_count=len(rules), elapsed_seconds=time.perf_counter() - started)

    y_pred: List[str] = []
    predict_started = time.perf_counter()
    for seq in X_test:
        pred_label, _ = predict_seq(seq, rules, labels_set)
        y_pred.append(pred_label)
    predict_elapsed = time.perf_counter() - predict_started

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    mcc = matthews_corrcoef(y_test, y_pred)

    rule_lengths = [len(rule.pattern) for rule in rules]
    average_rule_length = sum(rule_lengths) / len(rule_lengths) if rule_lengths else 0.0
    runtime = time.perf_counter() - started

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mcc": float(mcc),
        "runtime": float(runtime),
        "rule_count": int(len(rules)),
        "average_rule_length": float(average_rule_length),
    }

    logger.log_metric("accuracy", metrics["accuracy"])
    logger.log_metric("precision", metrics["precision"])
    logger.log_metric("recall", metrics["recall"])
    logger.log_metric("f1", metrics["f1"])
    logger.log_metric("mcc", metrics["mcc"])
    logger.log_metric("runtime", metrics["runtime"])
    logger.log_metric("rule_count", metrics["rule_count"])
    logger.log_metric("average_rule_length", metrics["average_rule_length"])
    logger.log_event("evaluation_complete", predict_seconds=predict_elapsed)

    experiment_id = f"baseline_{int(time.time())}"
    payload = {
        "experiment_id": experiment_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": None,
        "python_version": __import__("sys").version.replace("\n", " "),
        "configuration": config,
        "dataset": {"path": str(data_path), "samples": len(db), "labels": len(labels_set)},
        "seed": seed,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mcc": float(mcc),
        "runtime": float(runtime),
        "rule_count": int(len(rules)),
        "average_rule_length": float(average_rule_length),
    }

    result_record = build_result_record(config, payload, experiment_id)
    result_record["git_commit"] = result_record.get("git_commit")
    result_record["python_version"] = __import__("sys").version.replace("\n", " ")
    result_record["configuration"] = config
    result_record["dataset"] = payload["dataset"]
    result_record["seed"] = seed
    result_record["accuracy"] = payload["accuracy"]
    result_record["precision"] = payload["precision"]
    result_record["recall"] = payload["recall"]
    result_record["f1"] = payload["f1"]
    result_record["mcc"] = payload["mcc"]
    result_record["runtime"] = payload["runtime"]
    result_record["rule_count"] = payload["rule_count"]
    result_record["average_rule_length"] = payload["average_rule_length"]

    output_file = results_dir / f"{experiment_id}.json"
    save_json_record(output_file, result_record)
    logger.log_event("results_saved", path=str(output_file))
    logger.log_end()

    return result_record


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the original ISDS baseline experiment")
    parser.add_argument("--config", type=str, default=str(_default_config_path()))
    args = parser.parse_args()

    result = run_baseline(args.config)
    print(json.dumps({
        "experiment_id": result["experiment_id"],
        "accuracy": result["accuracy"],
        "precision": result["precision"],
        "recall": result["recall"],
        "f1": result["f1"],
        "mcc": result["mcc"],
        "runtime": result["runtime"],
        "rule_count": result["rule_count"],
        "average_rule_length": result["average_rule_length"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
