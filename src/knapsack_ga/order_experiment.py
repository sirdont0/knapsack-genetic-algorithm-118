"""Compare crossover methods after changing the order of the same items."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import random
import statistics as st
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

from .experiments import _write_csv
from .generators import generate_instance
from .genetic import GAConfig, run_ga
from .model import KnapsackInstance, is_feasible, relative_gap, solve_dp

CLASSES = ("uncorrelated", "weakly", "strongly")
METHODS = ("one_point", "uniform")
ORDERS = ("original", "density", "shuffle_1", "shuffle_2")
FOLLOWUP_ORDERS = ("density", "reverse_density", "alternating_density", "shuffle_1")


def item_orders(instance: KnapsackInstance, seed: int, *,
                followup: bool = False) -> dict[str, KnapsackInstance]:
    rng = random.Random(seed)
    ordered = tuple(sorted(instance.items, key=lambda item: Fraction(item.value, item.weight)))
    if followup:
        midpoint = (instance.n + 1) // 2
        low, high = ordered[:midpoint], ordered[midpoint:][::-1]
        alternating = tuple(item for pair in itertools.zip_longest(low, high)
                            for item in pair if item is not None)
        orders = {
            "density": ordered,
            "reverse_density": ordered[::-1],
            "alternating_density": alternating,
            "shuffle_1": tuple(rng.sample(instance.items, instance.n)),
        }
    else:
        orders = {
            "original": instance.items,
            "density": ordered,
            "shuffle_1": tuple(rng.sample(instance.items, instance.n)),
            "shuffle_2": tuple(rng.sample(instance.items, instance.n)),
        }
    return {label: replace(instance, items=items) for label, items in orders.items()}


def paired_effects(rows: list[dict]) -> dict[str, dict[str, list[float]]]:
    matched = {}
    for row in rows:
        key = row["instance"], row["order"], row["run_seed"]
        matched.setdefault(key, {})[row["crossover"]] = row["gap_pct"]
    effects = {}
    for (instance, order, _), pair in matched.items():
        effects.setdefault(order, {}).setdefault(instance, []).append(
            pair["one_point"] - pair["uniform"]
        )
    return effects


def interval(values: list[float]) -> list[float]:
    rng = random.Random(1182026)
    samples = sorted(st.mean(rng.choices(values, k=len(values))) for _ in range(5000))
    return [samples[125], samples[4874]]


def summarize(rows: list[dict], *, followup: bool = False) -> dict:
    paired = paired_effects(rows)
    summary = {}
    by_input = {order: {key: st.mean(ds) for key, ds in groups.items()}
                for order, groups in paired.items()}
    labels_to_report = FOLLOWUP_ORDERS if followup else (*ORDERS, "shuffled")
    for order in labels_to_report:
        labels = ORDERS[2:] if order == "shuffled" else (order,)
        input_means = [st.mean(by_input[label][key] for label in labels)
                       for key in by_input[labels[0]]]
        deltas = [d for label in labels for ds in paired[label].values() for d in ds]
        settings = {}
        for method in METHODS:
            selected = [r for r in rows if r["order"] in labels and r["crossover"] == method]
            settings[method] = {
                "mean_gap_pct": st.mean(r["gap_pct"] for r in selected),
                "median_ms": st.median(r["elapsed_ms"] for r in selected),
                "optimal": sum(r["optimal"] for r in selected),
            }
        summary[order] = {
            **settings,
            "advantage_pp": st.mean(input_means),
            "interval_pp": interval(input_means),
            "uniform_wins_ties_losses": [
                sum(d > 0 for d in deltas), sum(d == 0 for d in deltas), sum(d < 0 for d in deltas)
            ],
        }
    shuffle_labels = ("shuffle_1",) if followup else ORDERS[2:]
    interaction = [by_input["density"][key] - st.mean(by_input[label][key] for label in shuffle_labels)
                   for key in by_input["density"]]
    summary["density_minus_shuffled"] = {
        "advantage_pp": st.mean(interaction),
        "interval_pp": interval(interaction),
    }
    if followup:
        summary["layout_contrasts"] = layout_contrasts(rows)
    return summary


def layout_contrasts(rows: list[dict]) -> dict:
    gaps = {}
    for row in rows:
        key = row["order"], row["crossover"], row["instance"]
        gaps.setdefault(key, []).append(row["gap_pct"])
    inputs = sorted({row["instance"] for row in rows})
    contrasts = {}
    for order in FOLLOWUP_ORDERS[1:]:
        contrasts[order] = {}
        for method in METHODS:
            deltas = [st.mean(gaps[order, method, key]) - st.mean(gaps["density", method, key])
                      for key in inputs]
            contrasts[order][method] = {"mean_pp": st.mean(deltas), "interval_pp": interval(deltas)}
    return contrasts


def run(output: Path, *, inputs_per_class: int = 4, repeats: int = 8,
        population_size: int = 40, evaluations: int = 2000, followup: bool = False) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    base_seed = 1185000 if followup else 1184000
    run_order = random.Random(1182026)
    for family_index, family in enumerate(CLASSES):
        for trial in range(inputs_per_class):
            seed = base_seed + 100 * family_index + trial
            instance = generate_instance(100, family, max_weight=100,
                                         capacity_ratio=0.25, seed=seed)
            optimum = solve_dp(instance).total_value
            orders = item_orders(instance, seed + 1000, followup=followup)
            settings = list(itertools.product(orders, range(repeats), METHODS))
            run_order.shuffle(settings)
            for order, run_seed, method in settings:
                inst = orders[order]
                config = GAConfig(population_size=population_size, max_evaluations=evaluations,
                                  crossover=method, seed=run_seed)
                result = run_ga(inst, config)
                best = result.best
                if (best is None or not is_feasible(inst, best)
                        or best.total_value > optimum or result.evaluations != evaluations):
                    raise RuntimeError(f"Invalid result for {instance.name}, {order}, {method}, {run_seed}")
                rows.append(dict(instance=instance.name, family=family, instance_seed=seed,
                                 permutation_seed=seed + 1000, order=order, run_seed=run_seed,
                                 crossover=method, evaluations=result.evaluations,
                                 optimum=optimum, value=best.total_value, weight=best.total_weight,
                                 capacity=inst.capacity, optimal=int(best.total_value == optimum),
                                 gap_pct=relative_gap(optimum, best.total_value),
                                 elapsed_ms=result.elapsed_seconds * 1000))

    _write_csv(output / "runs.csv", rows)
    summary = dict(runs=len(rows), inputs=len(CLASSES) * inputs_per_class, repeats=repeats,
                   evaluations=evaluations, population_size=population_size,
                   platform=platform.platform(), python=platform.python_version(),
                   followup=followup, results=summarize(rows, followup=followup))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    output = args.output or Path("results/item_order_followup" if args.followup else "results/item_order")
    result = run(output, followup=args.followup)
    print(f"{result['runs']} runs on {result['inputs']} instances; results: {output}")


if __name__ == "__main__":
    main()
