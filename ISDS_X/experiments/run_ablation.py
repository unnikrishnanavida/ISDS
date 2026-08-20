from __future__ import annotations

import json
from pathlib import Path


ABLATIONS = [
    {"name": "baseline", "changes": []},
    {"name": "linear_memory_lcs", "changes": ["utils.LCS"]},
    {"name": "deterministic_cached_sbpso", "changes": ["sbpso.local_rng", "sbpso.fitness_cache"]},
    {"name": "optimized_mining", "changes": ["dpminer.support_cache", "dpminer.deterministic_order"]},
    {"name": "deterministic_prediction", "changes": ["utils.predict_seq_tie_breaking"]},
    {"name": "combined_candidate", "changes": ["all_above"]},
]


def main():
    out = Path("results/ablation_plan.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ABLATIONS, indent=2), encoding="utf-8")
    print(f"Created controlled ablation plan: {out}")


if __name__ == "__main__":
    main()
