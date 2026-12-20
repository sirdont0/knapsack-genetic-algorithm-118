"""Pinned kplib subset and paired external benchmark."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from .experiments import VARIANTS, _write_csv
from .genetic import GAConfig, run_ga
from .model import Item, KnapsackInstance, evaluate, greedy_density, relative_gap, solve_dp
from .svg import VARIANT_LABELS, write_bar_chart, write_line_chart

REVISION = "c5bea0df8169749caaba5ce7dfcf21437aa1ca5c"
SOURCE = f"https://raw.githubusercontent.com/likr/kplib/{REVISION}/"
FAMILIES = ("00Uncorrelated", "02StronglyCorrelated", "05SubsetSum", "09SpannerStronglyCorrelated")
PATHS = tuple(
    f"{family}/n{size:05d}/R01000/s{index:03d}.kp"
    for family, size, index in itertools.product(FAMILIES, (50, 100), (1, 5))
)
COMBINATIONS = (
    ("greedy_uniform", {"initialization": "greedy_mixed", "crossover": "uniform"}),
    ("uniform_penalty", {"crossover": "uniform", "constraint_handling": "penalty"}),
    ("greedy_penalty", {"initialization": "greedy_mixed", "constraint_handling": "penalty"}),
    ("greedy_uniform_penalty", {"initialization": "greedy_mixed", "crossover": "uniform", "constraint_handling": "penalty"}),
)
EXTERNAL_VARIANTS = VARIANTS + COMBINATIONS


def parse_kp(raw: bytes, name: str) -> KnapsackInstance:
    """Parse documented kplib format: n, capacity, then profit weight."""
    tokens = raw.decode("ascii").split()
    if len(tokens) < 2:
        raise ValueError("missing n/capacity")
    n, capacity = map(int, tokens[:2])
    if n < 1 or len(tokens) != 2 + 2 * n:
        raise ValueError("unexpected number of item fields")
    return KnapsackInstance(
        tuple(Item(weight=int(tokens[i + 1]), value=int(tokens[i]))
              for i in range(2, len(tokens), 2)), capacity, name
    )


def fetch_subset(root: Path) -> None:
    def fetch(relative: str) -> None:
        with urlopen(SOURCE + relative, timeout=30) as response:
            raw = response.read()
        if relative.endswith(".kp"):
            parse_kp(raw, relative)
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(fetch, (*PATHS, "README.md")))


def summarize(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    result = []
    for group_key, group in sorted(groups.items()):
        gaps = [r["gap_pct"] for r in group]
        result.append(dict(zip(keys, group_key)) | {
            "runs": len(group),
            "median_gap_pct": statistics.median(gaps),
            "mean_gap_pct": statistics.fmean(gaps),
            "optimal_runs": sum(r["optimal_found"] for r in group),
            "feasible_runs": sum(r["feasible_found"] for r in group),
            "better_than_greedy": sum(r["feasible_found"] and r["ga_value"] > r["greedy_value"] for r in group),
            "median_time_ms": statistics.median(r["ga_time_ms"] for r in group),
        })
    return result


def run_external(root: Path, output: Path, *, paths=PATHS, seeds=range(10),
                 population_size=40, max_evaluations=2000, repeats=5) -> dict:
    paths, seeds = tuple(paths), tuple(seeds)
    if not paths or not seeds or repeats < 1 or len(set(paths)) != len(paths) or len(set(seeds)) != len(seeds):
        raise ValueError("nonempty unique paths/seeds and positive repeats required")
    rows, baselines, convergence, inputs = [], [], [], []
    for relative in paths:
        raw = (root / relative).read_bytes()
        instance = parse_kp(raw, relative)
        family = relative.split("/")[0]
        inputs.append({"path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                       "n": instance.n, "capacity": instance.capacity})
        dp = solve_dp(instance)
        greedy = greedy_density(instance)
        times = {}
        for label, fn, expected in (("dp", solve_dp, dp), ("greedy", greedy_density, greedy)):
            durations = []
            for _ in range(repeats):
                start = time.perf_counter()
                actual = fn(instance)
                durations.append((time.perf_counter() - start) * 1000)
                if actual != expected:
                    raise RuntimeError("baseline changed between repeats")
            times[label + "_time_ms"] = statistics.median(durations)
        baseline = {"instance": relative, "family": family, "n": instance.n,
                    "capacity": instance.capacity, "opt_value": dp.total_value,
                    "greedy_value": greedy.total_value,
                    "greedy_gap_pct": relative_gap(dp.total_value, greedy.total_value), **times}
        baselines.append(baseline)
        for variant, overrides in EXTERNAL_VARIANTS:
            for seed in seeds:
                result = run_ga(instance, GAConfig(population_size=population_size,
                                max_evaluations=max_evaluations, seed=seed, **overrides))
                best = result.best
                if result.evaluations != max_evaluations or (best and (
                    best != evaluate(instance, best.genes) or best.total_weight > instance.capacity
                )):
                    raise RuntimeError("GA invariant violated")
                value = best.total_value if best else 0
                rows.append(baseline | {"variant": variant, "run_seed": seed,
                    "evaluations": result.evaluations, "ga_value": value,
                    "ga_weight": best.total_weight if best else 0,
                    "feasible_found": int(best is not None),
                    "optimal_found": int(best is not None and value == dp.total_value),
                    "gap_pct": relative_gap(dp.total_value, value) if best is not None else 100.0,
                    "ga_time_ms": result.elapsed_seconds * 1000,
                    "unique_fraction": result.history[-1].unique_fraction,
                    "feasible_fraction": result.history[-1].feasible_fraction})
                if relative == paths[-1]:
                    for point in result.history:
                        convergence.append({"variant": variant, "run_seed": seed,
                            "evaluations": point.evaluations,
                            "gap_pct": relative_gap(dp.total_value, point.best_feasible_value)})
        print(f"completed {relative}", flush=True)

    summary = summarize(rows, ("variant",))
    family_summary = summarize(rows, ("family", "variant"))
    per_instance = summarize(rows, ("instance", "variant"))
    paired = []
    lookup = {(r["instance"], r["run_seed"], r["variant"]): r for r in rows}
    for variant, _ in EXTERNAL_VARIANTS:
        if variant == "baseline":
            continue
        differences = [r["gap_pct"] - lookup[r["instance"], r["run_seed"], "baseline"]["gap_pct"]
                       for r in rows if r["variant"] == variant]
        paired.append({"variant": variant, "better": sum(d < 0 for d in differences),
                       "equal": sum(d == 0 for d in differences), "worse": sum(d > 0 for d in differences),
                       "mean_difference_pp": statistics.fmean(differences)})
    factorial = {
        (0, 0, 0): "baseline", (0, 1, 0): "uniform",
        (1, 0, 0): "greedy_seeded", (0, 0, 1): "penalty",
        (1, 1, 0): "greedy_uniform", (0, 1, 1): "uniform_penalty",
        (1, 0, 1): "greedy_penalty", (1, 1, 1): "greedy_uniform_penalty",
    }
    effects = []
    for factor, label in enumerate(("greedy_initialization", "uniform_crossover", "penalty")):
        for other in (0, 1):
            condition = 2 if factor != 2 else 0
            deltas = []
            for path, seed in itertools.product(paths, seeds):
                for levels in factorial:
                    if levels[factor] or levels[condition] != other:
                        continue
                    changed = list(levels)
                    changed[factor] = 1
                    deltas.append(lookup[path, seed, factorial[tuple(changed)]]["gap_pct"] -
                                  lookup[path, seed, factorial[levels]]["gap_pct"])
            effects.append({"factor": label, "condition": "penalty" if condition == 2 else "greedy_initialization",
                            "condition_level": other, "paired_contrasts": len(deltas),
                            "mean_difference_pp": statistics.fmean(deltas)})
    for name, records in (("runs", rows), ("baselines", baselines), ("summary", summary),
                          ("family_summary", family_summary), ("instance_summary", per_instance),
                          ("paired", paired), ("factor_effects", effects), ("convergence", convergence)):
        _write_csv(output / (name + ".csv"), records)
    manifest = {"source": SOURCE, "revision": REVISION, "license": "CC-BY-4.0",
                "inputs": inputs, "seeds": seeds, "population_size": population_size,
                "max_evaluations": max_evaluations, "baseline_repeats": repeats,
                "variants": dict(EXTERNAL_VARIANTS), "python": platform.python_version(),
                "platform": platform.platform(), "no_feasible_gap_sentinel": 100,
                "convergence_instance": paths[-1]}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    write_external_charts(output, summary, convergence)
    return {"instances": len(paths), "runs": len(rows)}


def write_external_charts(output: Path, summary: list[dict], convergence: list[dict]) -> None:
    write_bar_chart(output / "gap_by_variant.svg", title="kplib: среднее отставание от оптимума",
                    y_label="Среднее отставание, %",
                    values=[(VARIANT_LABELS[r["variant"]], r["mean_gap_pct"]) for r in summary])
    write_bar_chart(output / "optimal_by_variant.svg", title="kplib: доля точных ответов",
                    y_label="Точные ответы, %",
                    values=[(VARIANT_LABELS[r["variant"]], 100 * r["optimal_runs"] / r["runs"]) for r in summary])
    selected = ("baseline", "uniform", "greedy_seeded", "greedy_uniform")
    series = []
    for variant in selected:
        groups = {}
        for r in convergence:
            if r["variant"] == variant:
                groups.setdefault(r["evaluations"], []).append(r["gap_pct"])
        series.append((VARIANT_LABELS[variant], [(k, statistics.fmean(v)) for k, v in sorted(groups.items())]))
    write_line_chart(output / "convergence.svg", title="kplib: ход поиска на выбранном входе",
                     x_label="Число оценок", y_label="Среднее отставание лучшего ответа, %", series=series)



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/kplib"))
    parser.add_argument("--output", type=Path, default=Path("results/kplib"))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch_subset(args.data)
    options = dict(paths=PATHS[:1], seeds=range(2), population_size=10, max_evaluations=50, repeats=1) if args.quick else {}
    print(run_external(args.data, args.output, **options))


if __name__ == "__main__":
    main()
