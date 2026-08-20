"""Statistical validation CLI (Phase 30).

Compares ISDS (original) vs ISDS-X (candidate) across matched seeds using
paired t-test, Wilcoxon, bootstrap CI, and Cohen's d. Requires multiseed
records to exist (or runs them live with fewer seeds for a quick check).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]


def _collect_metric(path, metric):
    """Load a multiseed JSON and return the per-seed metric list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    runs = data.get("runs", [])
    values = []
    for r in runs:
        v = r.get(metric)
        if isinstance(v, (int, float)):
            values.append(float(v))
    return values


def _find_latest(subdir, prefix):
    import glob
    files = sorted(Path(ROOT / "results" / subdir).glob(f"{prefix}*.json"),
                   key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def run_stats_cli(args) -> None:
    from isdsx.statistics import full_paired_report

    metric = getattr(args, "metric", "accuracy")
    # Locate (or run) multiseed records for both packages.
    orig = _find_latest("multiseed", "multiseed_original_")
    cand = _find_latest("multiseed", "multiseed_candidate_")

    if orig is None or cand is None:
        print("No multiseed records found. Run first:")
        print("  python -m isdsx multiseed             (original)")
        print("  python -m isdsx multiseed --candidate (ISDS-X)")
        return

    a = _collect_metric(orig, metric)
    b = _collect_metric(cand, metric)

    # Only pair if same-length (same seed list). Otherwise report separately.
    report: Dict[str, Any] = {
        "metric": metric,
        "original_file": orig.name,
        "candidate_file": cand.name,
    }
    if len(a) == len(b) and a:
        report["paired"] = True
        report.update(full_paired_report(a, b, "original", "candidate"))
    else:
        report["paired"] = False
        report["original_values"] = a
        report["candidate_values"] = b

    path_dir = ROOT / "results" / "stats"
    path_dir.mkdir(parents=True, exist_ok=True)
    out = path_dir / f"stats_{metric}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    print(f"saved: {out}")