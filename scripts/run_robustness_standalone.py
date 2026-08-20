"""Standalone robustness runner that saves incrementally.

Avoids the tqdm-output interaction with interactive shells: progress bars are
disabled via TQDM_DISABLE, and each noise level is appended to the result file
immediately so partial results survive long runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isdsx.config import load_config
from isdsx.engine import run_pipeline
from isdsx.cli import _load_params, _activate_package


def run(legacy: bool, noise_levels, worker: int) -> None:
    _activate_package(not legacy)
    config = load_config(ROOT / "configs" / "baseline.yaml")
    p = _load_params(config)

    out_dir = ROOT / "results" / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "original" if legacy else "candidate"
    out_path = out_dir / f"robustness_{tag}.json"

    rows = []
    for noise in noise_levels:
        result = run_pipeline(
            data_path=p["data_path"], legacy=legacy, seed=p["seed"],
            test_size=p["test_size"], k=p["k"], max_rule=p["max_rule"],
            particles=p["particles"], max_iter=min(p["max_iter"], 50),
            c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
            workers=worker, noise=noise, quiet=True)
        row = {"noise": noise}
        row.update(result["metrics"])
        rows.append(row)
        # Incremental save after every level.
        out_path.write_text(
            json.dumps({"experiment": "robustness", "candidate": not legacy,
                        "seed": p["seed"], "rows": rows},
                       indent=2, default=str), encoding="utf-8")
        print(f"noise={noise:.2f} acc={row['accuracy']:.4f} "
              f"f1={row['f1_macro']:.4f} mcc={row['mcc']:.4f}", flush=True)
    print(f"saved: {out_path}", flush=True)


if __name__ == "__main__":
    # usage: python scripts/run_robustness_standalone.py <legacy|candidate> <noise levels...>
    which = sys.argv[1]
    levels = [float(x) for x in sys.argv[2:]] or [0.0, 0.05, 0.10, 0.20]
    run(legacy=(which == "legacy"), noise_levels=levels, worker=1)