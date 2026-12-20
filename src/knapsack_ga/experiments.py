"""Reproducible genetic-algorithm experiments and CSV/SVG output."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .generators import generate_instance
from .genetic import GAConfig, run_ga
from .model import greedy_density, relative_gap, solve_dp
from .svg import VARIANT_LABELS, write_bar_chart, write_line_chart

VARIANTS: tuple[tuple[str, dict[str, object]], ...] = (
    ("baseline", {}),
    ("uniform", {"crossover": "uniform"}),
    ("roulette", {"selection": "roulette"}),
    ("greedy_seeded", {"initialization": "greedy_mixed"}),
    ("penalty", {"constraint_handling": "penalty"}),
    ("adaptive_mutation", {"mutation_mode": "adaptive"}),
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_pilot(
    output_dir: Path,
    *,
    seeds: range = range(5),
    sizes: tuple[int, ...] = (50, 100, 200),
    correlations: tuple[str, ...] = ("uncorrelated", "weakly", "strongly"),
    population_size: int = 40,
    max_evaluations: int = 2_000,
    capacity_ratio: float = 0.5,
    baseline_repeats: int = 5,
) -> dict[str, int]:
    if baseline_repeats < 1:
        raise ValueError("baseline_repeats must be positive")
    seed_values = tuple(seeds)
    rows: list[dict[str, object]] = []
    convergence_rows: list[dict[str, object]] = []
    baseline_rows: list[dict[str, object]] = []
    instance_records: list[dict[str, object]] = []

    for size in sizes:
        for correlation_index, correlation in enumerate(correlations):
            instance_seed = 91_000 + size * 17 + correlation_index
            instance = generate_instance(
                size,
                correlation,
                capacity_ratio=capacity_ratio,
                seed=instance_seed,
            )
            instance_records.append(
                {
                    "name": instance.name,
                    "n": instance.n,
                    "correlation": correlation,
                    "capacity_ratio": capacity_ratio,
                    "capacity": instance.capacity,
                    "seed": instance_seed,
                    "items": [
                        {"weight": item.weight, "value": item.value}
                        for item in instance.items
                    ],
                }
            )

            dp_durations: list[float] = []
            optimum = solve_dp(instance)
            for _ in range(baseline_repeats):
                dp_started = time.perf_counter()
                repeated_optimum = solve_dp(instance)
                dp_durations.append((time.perf_counter() - dp_started) * 1_000)
                if repeated_optimum.total_value != optimum.total_value:
                    raise RuntimeError("repeated DP runs returned different optimum values")
            dp_ms = statistics.median(dp_durations)

            greedy_durations: list[float] = []
            greedy = greedy_density(instance)
            for _ in range(baseline_repeats):
                greedy_started = time.perf_counter()
                repeated_greedy = greedy_density(instance)
                greedy_durations.append((time.perf_counter() - greedy_started) * 1_000)
                if repeated_greedy.total_value != greedy.total_value:
                    raise RuntimeError("repeated greedy runs returned different values")
            greedy_ms = statistics.median(greedy_durations)
            greedy_gap = relative_gap(optimum.total_value, greedy.total_value)
            baseline_rows.append(
                {
                    "instance": instance.name,
                    "n": size,
                    "correlation": correlation,
                    "capacity_ratio": capacity_ratio,
                    "capacity": instance.capacity,
                    "instance_seed": instance_seed,
                    "opt_value": optimum.total_value,
                    "greedy_value": greedy.total_value,
                    "greedy_gap_pct": round(greedy_gap, 6),
                    "dp_time_ms": round(dp_ms, 4),
                    "greedy_time_ms": round(greedy_ms, 4),
                }
            )

            for variant, overrides in VARIANTS:
                for seed in seed_values:
                    config = GAConfig(
                        population_size=population_size,
                        max_evaluations=max_evaluations,
                        seed=seed,
                        **overrides,
                    )
                    result = run_ga(instance, config)
                    best_value = result.best.total_value if result.best else 0
                    best_weight = result.best.total_weight if result.best else 0
                    final_history = result.history[-1]
                    rows.append(
                        {
                            "instance": instance.name,
                            "n": size,
                            "correlation": correlation,
                            "capacity_ratio": capacity_ratio,
                            "capacity": instance.capacity,
                            "instance_seed": instance_seed,
                            "variant": variant,
                            "run_seed": seed,
                            "population_size": population_size,
                            "max_evaluations": max_evaluations,
                            "evaluations": result.evaluations,
                            "generations": result.generations,
                            "opt_value": optimum.total_value,
                            "ga_value": best_value,
                            "ga_weight": best_weight,
                            "feasible_found": int(result.best is not None),
                            "gap_pct": round(relative_gap(optimum.total_value, best_value), 6),
                            "optimal_found": int(best_value == optimum.total_value),
                            "greedy_value": greedy.total_value,
                            "greedy_gap_pct": round(greedy_gap, 6),
                            "ga_time_ms": round(result.elapsed_seconds * 1_000, 4),
                            "dp_time_ms": round(dp_ms, 4),
                            "greedy_time_ms": round(greedy_ms, 4),
                            "feasible_fraction": round(final_history.feasible_fraction, 6),
                            "unique_fraction": round(final_history.unique_fraction, 6),
                            "final_mutation_rate": round(final_history.mutation_rate, 8),
                        }
                    )

                    if size == 100 and correlation == "uncorrelated" and variant == "baseline":
                        for point in result.history:
                            convergence_rows.append(
                                {
                                    "run_seed": seed,
                                    "evaluations": point.evaluations,
                                    "best_gap_pct": round(
                                        relative_gap(optimum.total_value, point.best_feasible_value),
                                        6,
                                    ),
                                    "best_population_fitness": round(point.best_population_fitness, 6),
                                    "feasible_fraction": round(point.feasible_fraction, 6),
                                    "unique_fraction": round(point.unique_fraction, 6),
                                    "mutation_rate": round(point.mutation_rate, 8),
                                }
                            )

    grouped: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[(int(row["n"]), str(row["correlation"]), str(row["variant"]))].append(row)

    summary: list[dict[str, object]] = []
    for (size, correlation, variant), group in sorted(grouped.items()):
        gaps = [float(row["gap_pct"]) for row in group]
        times = [float(row["ga_time_ms"]) for row in group]
        feasible = [float(row["feasible_fraction"]) for row in group]
        unique = [float(row["unique_fraction"]) for row in group]
        mutation_rates = [float(row["final_mutation_rate"]) for row in group]
        greedy_gaps = [float(row["greedy_gap_pct"]) for row in group]
        better_than_greedy = sum(
            int(row["ga_value"]) > int(row["greedy_value"]) for row in group
        )
        equal_to_greedy = sum(
            int(row["ga_value"]) == int(row["greedy_value"]) for row in group
        )
        feasible_runs = sum(int(row["feasible_found"]) for row in group)
        summary.append(
            {
                "n": size,
                "correlation": correlation,
                "capacity_ratio": capacity_ratio,
                "variant": variant,
                "runs": len(group),
                "median_gap_pct": round(statistics.median(gaps), 6),
                "mean_gap_pct": round(statistics.fmean(gaps), 6),
                "optimal_rate_pct": round(
                    100.0 * sum(int(row["optimal_found"]) for row in group) / len(group), 2
                ),
                "feasible_run_rate_pct": round(100.0 * feasible_runs / len(group), 2),
                "no_feasible_runs": len(group) - feasible_runs,
                "median_greedy_gap_pct": round(statistics.median(greedy_gaps), 6),
                "better_than_greedy_pct": round(100.0 * better_than_greedy / len(group), 2),
                "equal_to_greedy_pct": round(100.0 * equal_to_greedy / len(group), 2),
                "median_time_ms": round(statistics.median(times), 4),
                "median_feasible_fraction": round(statistics.median(feasible), 6),
                "median_unique_fraction": round(statistics.median(unique), 6),
                "median_final_mutation_rate": round(statistics.median(mutation_rates), 8),
            }
        )

    _write_csv(output_dir / "runs.csv", rows)
    _write_csv(output_dir / "summary.csv", summary)
    _write_csv(output_dir / "convergence.csv", convergence_rows)
    _write_csv(output_dir / "baselines.csv", baseline_rows)
    (output_dir / "instances.json").write_text(
        json.dumps(instance_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "generator": {
            "name": "knapsack_ga.generators.generate_instance",
            "max_weight": 100,
            "radius_rule": "max(1, max_weight // 10)",
            "note": "Deterministic simplified correlation classes; not a Pisinger-compatible generator.",
        },
        "experiment": {
            "seeds": list(seed_values),
            "sizes": list(sizes),
            "correlations": list(correlations),
            "capacity_ratio": capacity_ratio,
            "population_size": population_size,
            "max_evaluations": max_evaluations,
            "baseline_repeats": baseline_repeats,
            "variants": {name: overrides for name, overrides in VARIANTS},
        },
        "note": "Synthetic-instance results apply only to the recorded generator, parameter grid, and runtime environment; they are not universal performance claims.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    chart_groups: dict[str, list[float]] = defaultdict(list)
    for row in summary:
        if int(row["n"]) == 100:
            chart_groups[str(row["variant"])].append(float(row["median_gap_pct"]))
    chart_values = [
        (VARIANT_LABELS.get(variant, variant), statistics.fmean(values))
        for variant, values in sorted(chart_groups.items())
    ]
    write_bar_chart(
        output_dir / "gap_by_variant.svg",
        title=f"Отставание вариантов ГА (100 предметов, вместимость {capacity_ratio:.0%})",
        y_label="Среднее медианных отставаний, %",
        values=chart_values,
    )
    correlation_labels = {'uncorrelated': 'незав.', 'weakly': 'слабая св.', 'strongly': 'сильная св.'}
    write_bar_chart(
        output_dir / "greedy_gap_by_instance.svg",
        title="Отставание жадного алгоритма на отдельных входах",
        y_label="Отставание от оптимума, %",
        values=[
            (f"{row['n']}, {correlation_labels.get(str(row['correlation']), 'сумма')}", float(row["greedy_gap_pct"]))
            for row in baseline_rows
        ],
    )

    by_evaluations: dict[int, list[float]] = defaultdict(list)
    for row in convergence_rows:
        by_evaluations[int(row["evaluations"])].append(float(row["best_gap_pct"]))
    convergence_series = [
        (VARIANT_LABELS["baseline"], [(x, statistics.fmean(values)) for x, values in sorted(by_evaluations.items())])
    ]
    write_line_chart(
        output_dir / "convergence.svg",
        title=f"Ход поиска (100 предметов, вместимость {capacity_ratio:.0%})",
        x_label="Число оценок",
        y_label="Отставание лучшего ответа, %",
        series=convergence_series,
    )

    return {
        "instances": len(sizes) * len(correlations),
        "runs": len(rows),
        "summary_rows": len(summary),
        "convergence_rows": len(convergence_rows),
        "baseline_rows": len(baseline_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/pilot"))
    parser.add_argument("--quick", action="store_true", help="run a smaller smoke pilot")
    args = parser.parse_args()
    if args.quick:
        counts = run_pilot(
            args.output,
            seeds=range(2),
            sizes=(30, 50),
            correlations=("uncorrelated", "strongly"),
            population_size=20,
            max_evaluations=500,
        )
    else:
        counts = run_pilot(args.output)
    print("Experiment complete:", counts)
    print("Results:", args.output.resolve())


if __name__ == "__main__":
    main()
