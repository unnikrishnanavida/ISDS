"""Run all remaining full experiments deterministically with reduced compute.

Usage:  python scripts/run_experiments.py [--max-iter 30] [--seeds 3]

Runs: ablation, compare, features, hpo, memory, scale.
Each writes to results/<experiment>/*.json and reports progress.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from isdsx.config import load_config
from isdsx.cli import _load_params, _activate_package, _record


def set_max_iter(max_iter: int) -> None:
    path = ROOT / "configs" / "baseline.yaml"
    data = path.read_text(encoding="utf-8")
    import re
    data = re.sub(r"(max_iter:\s*)\d+", rf"\g<1>{max_iter}", data)
    path.write_text(data, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    cfg_path = ROOT / "configs" / "baseline.yaml"
    backup = cfg_path.read_text(encoding="utf-8")
    set_max_iter(args.max_iter)
    print(f"Using max_iter={args.max_iter} (temporary config edit)", flush=True)
    try:
        _run_all(args)
    finally:
        cfg_path.write_text(backup, encoding="utf-8")
        print("config restored", flush=True)


def _run_all(args) -> None:
    print("\n=== Phase 11: ABLATION ===", flush=True)
    from isdsx.ablation import run_ablation_cli
    run_ablation_cli(types.SimpleNamespace(config=str(ROOT / "configs" / "baseline.yaml"),
                                           workers=1))

    print("\n=== Phase 19: COMPARE ===", flush=True)
    from isdsx.compare import run_compare_cli
    run_compare_cli(types.SimpleNamespace(candidate=False))

    print("\n=== Phase 8: FEATURES ===", flush=True)
    from isdsx.featureselection_cli import run_features_cli
    run_features_cli(types.SimpleNamespace(candidate=False, top_k=30, min_mi=0.0))

    print("\n=== Phase 10: HPO ===", flush=True)
    from isdsx.hpo import run_hpo_cli
    run_hpo_cli(types.SimpleNamespace(config=str(ROOT / "configs" / "baseline.yaml"),
                                      candidate=True, workers=1, n_trials=4))

    print("\n=== Phase 17: MEMORY ===", flush=True)
    from isdsx.memory import run_memory_cli
    run_memory_cli(types.SimpleNamespace(candidate=True, workers=1,
                                         config=str(ROOT / "configs" / "baseline.yaml"),
                                         max_iter=args.max_iter))

    print("\n=== Phase 18: SCALE ===", flush=True)
    from isdsx.scalability import run_scale_cli
    run_scale_cli(types.SimpleNamespace(candidate=False, workers=1,
                                        config=str(ROOT / "configs" / "baseline.yaml"),
                                        fractions=[0.25, 0.5, 1.0]))

    print("\nAll experiments complete.", flush=True)


if __name__ == "__main__":
    main()