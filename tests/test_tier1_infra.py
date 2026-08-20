from __future__ import annotations

import json
from pathlib import Path

import pytest

from isdsx.config import load_config
from isdsx.reproducibility import set_seed, build_result_record


CONFIG_PATH = Path(__file__).resolve().parents[1] / 'configs' / 'baseline.yaml'


def test_config_loading_and_validation():
    config = load_config(CONFIG_PATH)
    assert config['experiment']['seed'] == 42
    assert config['data']['test_size'] == 0.2
    assert config['mining']['k'] == 700
    assert config['optimization']['particles'] == 20
    assert config['objective_function']['lambda'] == 0.33


def test_seed_reproducibility_utility():
    random_state = set_seed(42)
    assert random_state == 42

    second_state = set_seed(42)
    assert second_state == 42


def test_result_serialization_round_trip():
    result = {
        'experiment_id': 'baseline-test',
        'timestamp': '2026-08-17T12:00:00Z',
        'seed': 42,
        'accuracy': 0.853,
        'f1': 0.83,
        'runtime': 1.2,
        'rule_count': 10,
        'average_rule_length': 4.5,
    }

    payload = json.dumps(result, sort_keys=True)
    decoded = json.loads(payload)

    assert decoded['experiment_id'] == 'baseline-test'
    assert decoded['seed'] == 42
    assert decoded['accuracy'] == 0.853


def test_run_baseline_module_imports():
    import experiments.run_baseline  # noqa: F401

    assert experiments.run_baseline.__name__ == 'experiments.run_baseline'
