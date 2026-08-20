from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Run repeated baseline experiments across seeds")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--output", default="results/multiseed.json")
    args = parser.parse_args()
    records = []
    for seed in args.seeds:
        # This runner intentionally records commands rather than silently
        # changing the scientific baseline configuration.
        records.append({"seed": seed, "status": "NOT_EXECUTED", "note": "Use a seed-aware experiment runner before scientific use."})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Wrote experiment plan to {output}")


if __name__ == "__main__":
    main()
