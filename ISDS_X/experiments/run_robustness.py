from __future__ import annotations

import json
from pathlib import Path

NOISE_LEVELS = [0.00, 0.05, 0.10, 0.15, 0.20]


def main():
    out = Path("results/robustness_plan.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    plan = [{"noise_fraction": x, "status": "PLANNED"} for x in NOISE_LEVELS]
    out.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Created robustness plan: {out}")


if __name__ == "__main__":
    main()
