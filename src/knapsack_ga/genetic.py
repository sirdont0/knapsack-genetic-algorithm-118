"""Configurable genetic algorithm for the 0/1 knapsack problem."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Literal

from .model import (
    KnapsackInstance,
    Solution,
    evaluate,
    greedy_density,
    is_feasible,
    repair,
)

Selection = Literal["tournament", "roulette"]
Crossover = Literal["one_point", "uniform"]
Initialization = Literal["random", "greedy_mixed"]
ConstraintHandling = Literal["repair", "penalty"]
MutationMode = Literal["fixed", "adaptive"]


@dataclass(frozen=True, slots=True)
class GAConfig:
    population_size: int = 80
    max_evaluations: int = 20_000
    crossover_rate: float = 0.9
    mutation_rate: float | None = None
    selection: Selection = "tournament"
    tournament_size: int = 3
    crossover: Crossover = "one_point"
    initialization: Initialization = "random"
    constraint_handling: ConstraintHandling = "repair"
    mutation_mode: MutationMode = "fixed"
    elite_size: int = 1
    stagnation_window: int = 25
    max_adaptive_multiplier: float = 8.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2")
        if self.max_evaluations < self.population_size:
            raise ValueError("max_evaluations must cover the initial population")
        if not 0 <= self.elite_size < self.population_size:
            raise ValueError("elite_size must be in [0, population_size)")
        if not 0.0 <= self.crossover_rate <= 1.0:
            raise ValueError("crossover_rate must be in [0, 1]")
        if self.mutation_rate is not None and not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in [0, 1]")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be at least 2")
        if self.selection not in ("tournament", "roulette"):
            raise ValueError("unsupported selection method")
        if self.crossover not in ("one_point", "uniform"):
            raise ValueError("unsupported crossover method")
        if self.initialization not in ("random", "greedy_mixed"):
            raise ValueError("unsupported initialization method")
        if self.constraint_handling not in ("repair", "penalty"):
            raise ValueError("unsupported constraint handling method")
        if self.mutation_mode not in ("fixed", "adaptive"):
            raise ValueError("unsupported mutation mode")
        if self.stagnation_window < 1:
            raise ValueError("stagnation_window must be positive")
        if self.max_adaptive_multiplier < 1.0:
            raise ValueError("max_adaptive_multiplier must be at least 1")


@dataclass(frozen=True, slots=True)
class GAHistoryPoint:
    generation: int
    evaluations: int
    best_feasible_value: int
    best_population_fitness: float
    mean_fitness: float
    feasible_fraction: float
    unique_fraction: float
    mutation_rate: float


@dataclass(frozen=True, slots=True)
class GAResult:
    best: Solution | None
    evaluations: int
    generations: int
    elapsed_seconds: float
    history: tuple[GAHistoryPoint, ...]
    seed: int


@dataclass(frozen=True, slots=True)
class _Individual:
    genes: tuple[int, ...]
    solution: Solution
    fitness: float


def _penalty_factor(instance: KnapsackInstance) -> float:
    return max(item.value / item.weight for item in instance.items)


def _make_individual(
    instance: KnapsackInstance,
    genes: tuple[int, ...] | list[int],
    handling: ConstraintHandling,
    penalty_factor: float,
) -> _Individual:
    normalized = tuple(genes)
    if handling == "repair":
        normalized = repair(instance, normalized)
    solution = evaluate(instance, normalized)
    overweight = max(0, solution.total_weight - instance.capacity)
    fitness = float(solution.total_value)
    if handling == "penalty":
        fitness -= penalty_factor * overweight
    return _Individual(normalized, solution, fitness)


def _initialize(
    instance: KnapsackInstance,
    config: GAConfig,
    rng: random.Random,
    penalty_factor: float,
) -> list[_Individual]:
    population: list[_Individual] = []
    greedy_genes = (
        greedy_density(instance).genes
        if config.initialization == "greedy_mixed"
        else None
    )
    for index in range(config.population_size):
        if greedy_genes is not None and index == 0:
            genes = greedy_genes
        else:
            genes = tuple(rng.getrandbits(1) for _ in range(instance.n))
        population.append(
            _make_individual(instance, genes, config.constraint_handling, penalty_factor)
        )
    return population


def _select_parent(
    population: list[_Individual], config: GAConfig, rng: random.Random
) -> _Individual:
    if config.selection == "tournament":
        size = min(config.tournament_size, len(population))
        contestants = rng.sample(population, size)
        return max(contestants, key=lambda individual: individual.fitness)

    minimum = min(individual.fitness for individual in population)
    weights = [individual.fitness - minimum + 1e-12 for individual in population]
    if not any(weight > 1e-12 for weight in weights):
        return rng.choice(population)
    return rng.choices(population, weights=weights, k=1)[0]


def _crossover(
    first: tuple[int, ...],
    second: tuple[int, ...],
    config: GAConfig,
    rng: random.Random,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    n = len(first)
    if n != len(second):
        raise ValueError("parent chromosomes must have equal length")
    if n < 2 or rng.random() >= config.crossover_rate:
        return first, second

    if config.crossover == "one_point":
        point = rng.randrange(1, n)
        return first[:point] + second[point:], second[:point] + first[point:]

    child_one: list[int] = []
    child_two: list[int] = []
    for gene_one, gene_two in zip(first, second):
        if rng.getrandbits(1):
            child_one.append(gene_one)
            child_two.append(gene_two)
        else:
            child_one.append(gene_two)
            child_two.append(gene_one)
    return tuple(child_one), tuple(child_two)


def _mutate(genes: tuple[int, ...], rate: float, rng: random.Random) -> tuple[int, ...]:
    return tuple(1 - bit if rng.random() < rate else bit for bit in genes)


def run_ga(
    instance: KnapsackInstance, config: GAConfig | None = None, *, deadline: float | None = None
) -> GAResult:
    """Run GA; optional absolute perf_counter deadline is a soft time limit.

    Initialization is always completed; only time-limited runs are nondeterministic.
    """
    config = config or GAConfig()
    rng = random.Random(config.seed)
    started = time.perf_counter()
    penalty_factor = _penalty_factor(instance)
    population = _initialize(instance, config, rng, penalty_factor)
    evaluations = len(population)
    generation = 0

    best_feasible: Solution | None = None
    for individual in population:
        if is_feasible(instance, individual.solution):
            if best_feasible is None or individual.solution.total_value > best_feasible.total_value:
                best_feasible = individual.solution

    best_fitness_seen = max(individual.fitness for individual in population)
    last_fitness_improvement = 0
    base_mutation_rate = (
        config.mutation_rate if config.mutation_rate is not None else 1.0 / instance.n
    )
    current_mutation_rate = base_mutation_rate
    history: list[GAHistoryPoint] = []

    def snapshot() -> GAHistoryPoint:
        feasible_fraction = sum(
            1 for individual in population if is_feasible(instance, individual.solution)
        ) / len(population)
        unique_fraction = len({individual.genes for individual in population}) / len(population)
        return GAHistoryPoint(
            generation=generation,
            evaluations=evaluations,
            best_feasible_value=best_feasible.total_value if best_feasible else 0,
            best_population_fitness=max(individual.fitness for individual in population),
            mean_fitness=sum(individual.fitness for individual in population) / len(population),
            feasible_fraction=feasible_fraction,
            unique_fraction=unique_fraction,
            mutation_rate=current_mutation_rate,
        )

    history.append(snapshot())

    while evaluations < config.max_evaluations and (
        deadline is None or time.perf_counter() < deadline
    ):
        generation += 1
        ranked = sorted(
            population,
            key=lambda individual: (individual.fitness, individual.solution.total_value),
            reverse=True,
        )
        next_population = ranked[: config.elite_size]
        stagnation = generation - last_fitness_improvement
        if config.mutation_mode == "adaptive":
            multiplier = min(
                config.max_adaptive_multiplier,
                1.0 + stagnation // config.stagnation_window,
            )
            mutation_rate = min(
                max(0.25, base_mutation_rate), base_mutation_rate * multiplier
            )
        else:
            mutation_rate = base_mutation_rate
        current_mutation_rate = mutation_rate

        while (
            len(next_population) < config.population_size
            and evaluations < config.max_evaluations
            and (deadline is None or time.perf_counter() < deadline)
        ):
            parent_one = _select_parent(population, config, rng)
            parent_two = _select_parent(population, config, rng)
            children = _crossover(parent_one.genes, parent_two.genes, config, rng)
            for child_genes in children:
                if (
                    len(next_population) >= config.population_size
                    or evaluations >= config.max_evaluations
                    or (deadline is not None and time.perf_counter() >= deadline)
                ):
                    break
                mutated = _mutate(child_genes, mutation_rate, rng)
                child = _make_individual(
                    instance, mutated, config.constraint_handling, penalty_factor
                )
                next_population.append(child)
                evaluations += 1

                if is_feasible(instance, child.solution):
                    if best_feasible is None or child.solution.total_value > best_feasible.total_value:
                        best_feasible = child.solution
                if child.fitness > best_fitness_seen:
                    best_fitness_seen = child.fitness
                    last_fitness_improvement = generation

        if not next_population:
            break
        population = next_population
        history.append(snapshot())

    return GAResult(
        best=best_feasible,
        evaluations=evaluations,
        generations=generation,
        elapsed_seconds=time.perf_counter() - started,
        history=tuple(history),
        seed=config.seed,
    )
