#!/usr/bin/env python3
"""Run the reproducible 0/1 knapsack GA study at two capacity ratios."""

from __future__ import annotations

import argparse
from pathlib import Path

from knapsack_ga.experiments import run_pilot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--output-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")

    for capacity_ratio, prefix in ((0.5, "extended"), (0.25, "restrictive")):
        name = f"{prefix}_{args.seeds}"
        counts = run_pilot(
            args.output_root / name,
            seeds=range(args.seeds),
            sizes=(50, 100, 200, 500),
            correlations=("uncorrelated", "weakly", "strongly"),
            population_size=40,
            max_evaluations=2_000,
            capacity_ratio=capacity_ratio,
            baseline_repeats=5,
        )
        print(f"{name}: {counts}", flush=True)


if __name__ == "__main__":
    main()
