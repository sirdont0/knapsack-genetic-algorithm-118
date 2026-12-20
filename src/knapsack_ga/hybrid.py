"""Bounded local polishing of the best feasible GA chromosome."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cmp_to_key
import time

from .genetic import GAConfig, GAResult, run_ga
from .model import KnapsackInstance, Solution, evaluate, is_feasible, _compare_density_descending


@dataclass(frozen=True, slots=True)
class HybridResult:
    ga: GAResult
    best: Solution | None
    swaps: int
    swap_checks: int
    elapsed_seconds: float


def polish(instance: KnapsackInstance, start: Solution, *, max_swaps: int = 3,
           deadline: float | None = None) -> tuple[Solution, int, int]:
    """Greedy fill and bounded best-improving feasible 1-for-1 exchanges."""
    if max_swaps < 0:
        raise ValueError('max_swaps must be nonnegative')
    start = evaluate(instance, start.genes)
    if not is_feasible(instance, start):
        raise ValueError('local search requires a feasible start')
    if deadline is not None and time.perf_counter() >= deadline:
        return start, 0, 0
    items = instance.items
    genes = list(start.genes)
    remaining = instance.capacity - start.total_weight
    order = sorted(range(instance.n), key=cmp_to_key(
        lambda a, b: _compare_density_descending(instance, a, b)))

    def fill() -> None:
        nonlocal remaining
        for i in order:
            if not genes[i] and items[i].weight <= remaining:
                genes[i] = 1
                remaining -= items[i].weight

    fill()
    swaps = checks = 0
    for _ in range(max_swaps):
        selected = [i for i, bit in enumerate(genes) if bit]
        excluded = [i for i, bit in enumerate(genes) if not bit]
        best_gain = 0
        pair = None
        for i in selected:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            a = items[i]
            for j in excluded:
                checks += 1
                b = items[j]
                gain = b.value - a.value
                if gain > best_gain and b.weight <= remaining + a.weight:
                    best_gain, pair = gain, (i, j)
        if pair is None:
            break
        i, j = pair
        genes[i], genes[j] = 0, 1
        remaining += items[i].weight - items[j].weight
        swaps += 1
        fill()
        if deadline is not None and time.perf_counter() >= deadline:
            break
    return evaluate(instance, genes), swaps, checks


def run_hybrid(instance: KnapsackInstance, config: GAConfig, *,
               time_limit: float | None = None, max_swaps: int = 3) -> HybridResult:
    if time_limit is not None and time_limit <= 0:
        raise ValueError('time limit must be positive')
    started = time.perf_counter()
    deadline = None if time_limit is None else started + time_limit
    ga = run_ga(instance, config, deadline=None if deadline is None else started + 0.8 * time_limit)
    best, swaps, checks = ga.best, 0, 0
    if best is not None:
        best, swaps, checks = polish(instance, best, max_swaps=max_swaps, deadline=deadline)
    return HybridResult(ga, best, swaps, checks, time.perf_counter() - started)
