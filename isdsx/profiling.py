"""Pipeline profiling (Phase 16)."""
from __future__ import annotations

import cProfile
import pstats
from typing import Optional

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def run_profile_cli(args) -> None:
    import json
    from isdsx.core.configuration import load_config
    from isdsx.cli import _activate_package, _record, _load_params

    _activate_package(getattr(args, "candidate", False))
    config = load_config(args.config)
    p = _load_params(config)

    prof = cProfile.Profile()
    prof.enable()
    from isdsx.engine import run_pipeline
    result = run_pipeline(
        data_path=p["data_path"], legacy=not args.candidate,
        seed=p["seed"], test_size=p["test_size"],
        k=p["k"], max_rule=p["max_rule"], particles=p["particles"],
        max_iter=args.max_iter, c1=p["c1"], c2=p["c2"], c3=p["c3"], c4=p["c4"],
        workers=args.workers, quiet=True)
    prof.disable()

    stats = pstats.Stats(prof).sort_stats("cumtime")
    stats.dump_stats(args.output)

    # Top-20 cumulative-time rows for the report record.
    import io
    buf = io.StringIO()
    stats.stream = buf
    stats.print_stats(20)
    top = buf.getvalue()

    payload = {
        "experiment": "profile", "candidate": bool(args.candidate),
        "max_iter": args.max_iter, "profile_file": str(args.output),
        "metrics": result["metrics"], "top_cumtime": top[:8000],
    }
    path = _record("profile", payload, subdir="profile")
    print(f"profiled with max_iter={args.max_iter}; saved: {path}")
    print(top[:3000])