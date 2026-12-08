"""Memory-usage measurement (Phase 17).

Uses ``tracemalloc`` around the full pipeline to report peak memory and the
top allocations. This gives the project measured memory evidence rather than
assumptions.
"""
from __future__ import annotations

import json
import tracemalloc
from typing import Any, Dict

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def run_memory_cli(args) -> None:
    from isdsx.core.configuration import load_config
    from isdsx.cli import _activate_package, _record, _load_params

    _activate_package(getattr(args, "candidate", False))
    config = load_config(args.config)
    p = _load_params(config)

    tracemalloc.start()

    from isdsx.engine import run_pipeline
    result = run_pipeline(
        data_path=p["data_path"], legacy=not args.candidate,
        seed=p["seed"], test_size=p["test_size"],
        k=p["k"], max_rule=p["max_rule"], particles=p["particles"],
        max_iter=args.max_iter, c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
        workers=args.workers, quiet=True)

    current, peak = tracemalloc.get_traced_memory()
    snap = tracemalloc.take_snapshot()
    tracemalloc.stop()

    stats = snap.statistics("lineno")[:15]
    top = [{"file": str(s.traceback[0].filename), "line": s.traceback[0].lineno,
            "size_kb": round(s.size / 1024, 1), "count": s.count} for s in stats]

    metrics = result["metrics"]
    metrics["peak_memory_mb"] = peak / (1024 * 1024)
    metrics["current_memory_mb"] = current / (1024 * 1024)

    payload = {
        "experiment": "memory", "candidate": bool(args.candidate),
        "max_iter": args.max_iter,
        "peak_memory_mb": round(peak / (1024 * 1024), 3),
        "metrics": metrics, "top_allocations": top,
    }
    path = _record("memory", payload, subdir="memory")
    print(f"peak memory: {peak / (1024 * 1024):.2f} MB")
    print(f"current: {current / (1024 * 1024):.2f} MB")
    print(f"rules: {metrics['rule_count']}  rt: {metrics['runtime_total']:.1f}s")
    print(f"saved: {path}")