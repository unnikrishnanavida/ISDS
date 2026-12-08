"""Common JSON run-directory artifact writer."""

import json
from pathlib import Path
from typing import Any


def write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON atomically enough for small experiment artifacts and return the path."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str, sort_keys=True),
                        encoding="utf-8")
    return out_path


def create_unique_run_dir(root: str | Path, run_id: str) -> Path:
    """Create a run directory only for a not-yet-used run identifier."""
    out_dir = Path(root) / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    return out_dir
