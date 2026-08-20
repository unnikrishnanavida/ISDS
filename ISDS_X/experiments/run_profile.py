from __future__ import annotations

import argparse
import cProfile
import pstats
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description="Profile an ISDS-X experiment runner")
    parser.add_argument("--output", default="results/profile.prof")
    parser.add_argument("--dataset", default=str(ROOT / "dataset_question.txt"))
    args = parser.parse_args()
    from experiments.run_isdsx import run_once

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    profiler = cProfile.Profile()
    profiler.enable()
    dataset = Path(args.dataset).resolve() if hasattr(args, "dataset") else ROOT / "dataset_question.txt"
    run_once(dataset, seed=42, max_iter=10, particles=10)
    profiler.disable()
    profiler.dump_stats(str(output))
    stats = pstats.Stats(profiler).sort_stats("cumtime")
    stats.print_stats(30)


if __name__ == "__main__":
    main()
