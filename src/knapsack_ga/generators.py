"""Deterministic synthetic knapsack-instance generators."""

from __future__ import annotations

import random

from .model import Item, KnapsackInstance


CORRELATION_TYPES = ("uncorrelated", "weakly", "strongly", "subset_sum")


def generate_instance(
    n: int,
    correlation: str = "uncorrelated",
    *,
    capacity_ratio: float = 0.5,
    max_weight: int = 100,
    seed: int = 0,
    name: str | None = None,
) -> KnapsackInstance:
    """Generate a reproducible instance with a controlled correlation class.

    This is a compact study generator inspired by common knapsack benchmark
    classes. It is not claimed to reproduce Pisinger's original generator.
    """
    if n < 1:
        raise ValueError("n must be positive")
    if correlation not in CORRELATION_TYPES:
        raise ValueError(f"unknown correlation type: {correlation}")
    if not 0.0 < capacity_ratio <= 1.0:
        raise ValueError("capacity_ratio must be in (0, 1]")
    if max_weight < 2:
        raise ValueError("max_weight must be at least 2")

    rng = random.Random(seed)
    radius = max(1, max_weight // 10)
    items: list[Item] = []
    for _ in range(n):
        weight = rng.randint(1, max_weight)
        if correlation == "uncorrelated":
            value = rng.randint(1, max_weight)
        elif correlation == "weakly":
            value = rng.randint(max(1, weight - radius), weight + radius)
        elif correlation == "strongly":
            value = weight + radius
        else:
            value = weight
        items.append(Item(weight=weight, value=value))

    capacity = max(1, int(sum(item.weight for item in items) * capacity_ratio))
    instance_name = name or f"n{n}_{correlation}_r{capacity_ratio:g}_s{seed}"
    return KnapsackInstance(tuple(items), capacity, instance_name)
