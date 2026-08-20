from __future__ import annotations

import json
import os
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def set_seed(seed: int) -> int:
    random.seed(seed)
    np.random.seed(seed)
    return seed


def _git_command(*args: str) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        if result.returncode != 0:
            return None
        return result.stdout.strip()
    except FileNotFoundError:
        return None


def get_git_commit() -> Optional[str]:
    return _git_command("rev-parse", "HEAD")


def get_git_branch() -> Optional[str]:
    return _git_command("rev-parse", "--abbrev-ref", "HEAD")


def get_git_status() -> Optional[str]:
    return _git_command("status", "--short")


def build_result_record(config: Dict[str, Any], metrics: Dict[str, Any], experiment_id: str) -> Dict[str, Any]:
    record = {
        "experiment_id": experiment_id,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": get_git_commit(),
        "git_branch": get_git_branch(),
        "git_status": get_git_status(),
        "python_version": __import__("sys").version.replace("\n", " "),
        "configuration": config,
        "seed": int(config.get("experiment", {}).get("seed", 42)),
        "metrics": metrics,
    }
    return record


def save_json_record(path: Path | str, payload: Dict[str, Any]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    return out_path
