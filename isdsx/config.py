from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Union

import yaml


class ConfigError(ValueError):
    """Raised when a config is missing or invalid."""


def _coerce_path(value: Union[str, Path]) -> Path:
    return Path(value)


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    config_path = _coerce_path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    if not isinstance(data, dict):
        raise ConfigError(f"Configuration file must contain a mapping: {config_path}")

    _validate_config(data)
    return copy.deepcopy(data)


def _validate_config(config: Dict[str, Any]) -> None:
    required_sections = {
        "experiment": {"seed"},
        "data": {"test_size"},
        "mining": {"k", "max_rule"},
        "optimization": {"particles", "max_iter", "c1", "c2", "c3", "c4"},
        "objective_function": {"lambda"},
    }

    for section, keys in required_sections.items():
        section_data = config.get(section)
        if not isinstance(section_data, dict):
            raise ConfigError(f"Missing required config section: {section}")
        missing = keys - set(section_data)
        if missing:
            raise ConfigError(f"Missing required keys in '{section}': {sorted(missing)}")

    if not isinstance(config["experiment"]["seed"], int):
        raise ConfigError("experiment.seed must be an integer")

    if not 0.0 < float(config["data"]["test_size"]) < 1.0:
        raise ConfigError("data.test_size must be between 0 and 1")

    if int(config["mining"]["k"]) <= 0:
        raise ConfigError("mining.k must be positive")

    if int(config["mining"]["max_rule"]) <= 0:
        raise ConfigError("mining.max_rule must be positive")

    if int(config["optimization"]["particles"]) <= 0:
        raise ConfigError("optimization.particles must be positive")

    if int(config["optimization"]["max_iter"]) <= 0:
        raise ConfigError("optimization.max_iter must be positive")

    if float(config["objective_function"]["lambda"]) < 0:
        raise ConfigError("objective_function.lambda must be non-negative")


def get_value(config: Dict[str, Any], dotted_path: str, default: Any = None) -> Any:
    current: Any = config
    for key in dotted_path.split('.'):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current
