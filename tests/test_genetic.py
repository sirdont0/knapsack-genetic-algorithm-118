import unittest

from knapsack_ga.generators import generate_instance
from knapsack_ga.genetic import GAConfig, run_ga
from knapsack_ga.model import Item, KnapsackInstance, is_feasible, solve_dp


class GeneticAlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.instance = generate_instance(35, "weakly", seed=42)

    def test_repair_mode_returns_feasible_solution(self):
        result = run_ga(
            self.instance,
            GAConfig(population_size=20, max_evaluations=400, seed=9),
        )
        self.assertIsNotNone(result.best)
        self.assertTrue(is_feasible(self.instance, result.best))
        self.assertLessEqual(result.evaluations, 400)

    def test_fixed_seed_is_reproducible(self):
        config = GAConfig(population_size=20, max_evaluations=400, seed=11)
        first = run_ga(self.instance, config)
        second = run_ga(self.instance, config)
        self.assertEqual(first.best, second.best)
        self.assertEqual(first.history, second.history)
        self.assertEqual(first.evaluations, second.evaluations)

    def test_penalty_mode_tracks_only_feasible_best(self):
        result = run_ga(
            self.instance,
            GAConfig(
                population_size=20,
                max_evaluations=400,
                constraint_handling="penalty",
                seed=4,
            ),
        )
        if result.best is not None:
            self.assertTrue(is_feasible(self.instance, result.best))

    def test_penalty_mode_can_explicitly_return_no_feasible_candidate(self):
        instance = KnapsackInstance((Item(2, 5),), capacity=0)
        result = run_ga(
            instance,
            GAConfig(
                population_size=4,
                max_evaluations=4,
                constraint_handling="penalty",
                seed=2,
            ),
        )
        self.assertIsNone(result.best)
        self.assertEqual(result.history[-1].feasible_fraction, 0.0)

    def test_variants_run(self):
        variants = (
            GAConfig(population_size=16, max_evaluations=200, crossover="uniform", seed=1),
            GAConfig(population_size=16, max_evaluations=200, selection="roulette", seed=1),
            GAConfig(population_size=16, max_evaluations=200, initialization="greedy_mixed", seed=1),
            GAConfig(population_size=16, max_evaluations=200, mutation_mode="adaptive", seed=1),
        )
        for config in variants:
            result = run_ga(self.instance, config)
            self.assertEqual(result.evaluations, config.max_evaluations)
            self.assertGreaterEqual(result.generations, 1)

    def test_adaptive_mutation_increases_after_stagnation(self):
        from knapsack_ga.model import Item, KnapsackInstance

        instance = KnapsackInstance(tuple(Item(1, 1) for _ in range(100)), 0)
        result = run_ga(
            instance,
            GAConfig(
                population_size=4,
                max_evaluations=40,
                mutation_mode="adaptive",
                stagnation_window=2,
                max_adaptive_multiplier=4,
                seed=3,
            ),
        )
        self.assertGreater(result.history[-1].mutation_rate, result.history[0].mutation_rate)

    def test_adaptive_mutation_never_reduces_the_base_rate(self):
        result = run_ga(
            self.instance,
            GAConfig(
                population_size=16,
                max_evaluations=32,
                mutation_rate=0.5,
                mutation_mode="adaptive",
                seed=7,
            ),
        )
        self.assertGreaterEqual(result.history[-1].mutation_rate, 0.5)

    def test_ga_result_does_not_exceed_exact_optimum(self):
        optimum = solve_dp(self.instance)
        result = run_ga(
            self.instance,
            GAConfig(population_size=30, max_evaluations=1_000, seed=19),
        )
        self.assertIsNotNone(result.best)
        self.assertLessEqual(result.best.total_value, optimum.total_value)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            GAConfig(population_size=1)
        with self.assertRaises(ValueError):
            GAConfig(population_size=10, max_evaluations=9)
        with self.assertRaises(ValueError):
            GAConfig(selection="unknown")


if __name__ == "__main__":
    unittest.main()
