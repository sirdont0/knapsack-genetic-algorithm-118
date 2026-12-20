"""Problem model and classical baselines for 0/1 knapsack."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cmp_to_key
from typing import Sequence


@dataclass(frozen=True, slots=True)
class Item:
    weight: int
    value: int

    def __post_init__(self) -> None:
        if isinstance(self.weight, bool) or not isinstance(self.weight, int):
            raise TypeError("item weight must be an integer")
        if isinstance(self.value, bool) or not isinstance(self.value, int):
            raise TypeError("item value must be an integer")
        if self.weight <= 0:
            raise ValueError("item weight must be positive")
        if self.value <= 0:
            raise ValueError("item value must be positive")


@dataclass(frozen=True, slots=True)
class KnapsackInstance:
    items: tuple[Item, ...]
    capacity: int
    name: str = "instance"

    def __post_init__(self) -> None:
        if isinstance(self.capacity, bool) or not isinstance(self.capacity, int):
            raise TypeError("capacity must be an integer")
        if self.capacity < 0:
            raise ValueError("capacity must be non-negative")
        normalized = tuple(self.items)
        if not normalized:
            raise ValueError("an instance must contain at least one item")
        if any(not isinstance(item, Item) for item in normalized):
            raise TypeError("items must contain Item objects")
        object.__setattr__(self, "items", normalized)

    @property
    def n(self) -> int:
        return len(self.items)


@dataclass(frozen=True, slots=True)
class Solution:
    genes: tuple[int, ...]
    total_weight: int
    total_value: int

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return tuple(i for i, bit in enumerate(self.genes) if bit)


def evaluate(instance: KnapsackInstance, genes: Sequence[int]) -> Solution:
    """Evaluate a chromosome. Feasibility is checked by the caller."""
    if len(genes) != instance.n:
        raise ValueError(f"expected {instance.n} genes, got {len(genes)}")
    normalized_values: list[int] = []
    for bit in genes:
        if isinstance(bit, bool) or not isinstance(bit, int):
            raise TypeError("genes must be integers 0 or 1")
        if bit not in (0, 1):
            raise ValueError("genes must be binary")
        normalized_values.append(bit)
    normalized = tuple(normalized_values)
    total_weight = sum(
        item.weight for item, bit in zip(instance.items, normalized) if bit
    )
    total_value = sum(
        item.value for item, bit in zip(instance.items, normalized) if bit
    )
    return Solution(normalized, total_weight, total_value)


def is_feasible(instance: KnapsackInstance, solution: Solution) -> bool:
    return solution.total_weight <= instance.capacity


def _compare_density_ascending(
    instance: KnapsackInstance, left: int, right: int
) -> int:
    a = instance.items[left]
    b = instance.items[right]
    lhs = a.value * b.weight
    rhs = b.value * a.weight
    if lhs < rhs:
        return -1
    if lhs > rhs:
        return 1
    return (left > right) - (left < right)


def _compare_density_descending(
    instance: KnapsackInstance, left: int, right: int
) -> int:
    return -_compare_density_ascending(instance, left, right)


def repair(instance: KnapsackInstance, genes: Sequence[int]) -> tuple[int, ...]:
    """Make a chromosome feasible by removing the lowest-density items."""
    solution = evaluate(instance, genes)
    if solution.total_weight <= instance.capacity:
        return solution.genes

    repaired = list(solution.genes)
    selected = [i for i, bit in enumerate(repaired) if bit]
    selected.sort(key=cmp_to_key(lambda a, b: _compare_density_ascending(instance, a, b)))
    total_weight = solution.total_weight
    for index in selected:
        if total_weight <= instance.capacity:
            break
        repaired[index] = 0
        total_weight -= instance.items[index].weight
    return tuple(repaired)


def greedy_density(instance: KnapsackInstance) -> Solution:
    """Greedy baseline: take items by decreasing value-to-weight ratio."""
    order = sorted(
        range(instance.n),
        key=cmp_to_key(lambda a, b: _compare_density_descending(instance, a, b)),
    )
    genes = [0] * instance.n
    remaining = instance.capacity
    for index in order:
        item = instance.items[index]
        if item.weight <= remaining:
            genes[index] = 1
            remaining -= item.weight
    return evaluate(instance, genes)


def solve_dp(
    instance: KnapsackInstance, *, max_cells: int = 50_000_000
) -> Solution:
    """Solve exactly with O(nW) time and O(nW) byte reconstruction storage.

    The value DP uses a one-dimensional array. A byte per item/capacity state
    records whether that item improved the state, allowing reconstruction.
    The guard prevents accidental allocation of an excessively large table.
    """
    n = instance.n
    capacity = instance.capacity
    cells = n * (capacity + 1)
    if cells > max_cells:
        raise ValueError(
            f"DP reconstruction table would contain {cells:,} cells; "
            f"limit is {max_cells:,}"
        )

    dp = [0] * (capacity + 1)
    take = [bytearray(capacity + 1) for _ in range(n)]

    for i, item in enumerate(instance.items):
        for current_capacity in range(capacity, item.weight - 1, -1):
            candidate = dp[current_capacity - item.weight] + item.value
            if candidate > dp[current_capacity]:
                dp[current_capacity] = candidate
                take[i][current_capacity] = 1

    genes = [0] * n
    remaining = capacity
    for i in range(n - 1, -1, -1):
        if take[i][remaining]:
            genes[i] = 1
            remaining -= instance.items[i].weight

    result = evaluate(instance, genes)
    if result.total_value != dp[capacity] or not is_feasible(instance, result):
        raise RuntimeError("DP reconstruction invariant failed")
    return result


def relative_gap(optimum: int, candidate: int) -> float:
    if optimum < 0 or candidate < 0:
        raise ValueError("objective values must be non-negative")
    if candidate > optimum:
        raise ValueError("candidate value cannot exceed the known optimum")
    if optimum == 0:
        return 0.0
    return (optimum - candidate) / optimum * 100.0
