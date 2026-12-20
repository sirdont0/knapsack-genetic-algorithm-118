import itertools
import random
import unittest

from knapsack_ga.generators import generate_instance
from knapsack_ga.model import (
    Item,
    KnapsackInstance,
    evaluate,
    greedy_density,
    is_feasible,
    repair,
    solve_dp,
)


class ModelTests(unittest.TestCase):
    def test_item_validation(self):
        with self.assertRaises(ValueError):
            Item(0, 1)
        with self.assertRaises(ValueError):
            Item(1, 0)

    def test_evaluate(self):
        instance = KnapsackInstance((Item(2, 5), Item(3, 7)), 3)
        solution = evaluate(instance, (0, 1))
        self.assertEqual(solution.total_weight, 3)
        self.assertEqual(solution.total_value, 7)
        self.assertEqual(solution.selected_indices, (1,))

    def test_evaluate_rejects_non_integer_or_non_binary_genes(self):
        instance = KnapsackInstance((Item(2, 5), Item(3, 7)), 3)
        with self.assertRaises(TypeError):
            evaluate(instance, (True, 0))
        with self.assertRaises(TypeError):
            evaluate(instance, (0.0, 1))
        with self.assertRaises(ValueError):
            evaluate(instance, (0, 2))

    def test_repair_restores_feasibility(self):
        instance = KnapsackInstance((Item(5, 5), Item(2, 8), Item(3, 6)), 5)
        repaired = repair(instance, (1, 1, 1))
        solution = evaluate(instance, repaired)
        self.assertTrue(is_feasible(instance, solution))
        self.assertEqual(solution.total_weight, 5)
        self.assertEqual(solution.total_value, 14)

    def test_repair_leaves_feasible_chromosome_unchanged(self):
        instance = KnapsackInstance((Item(2, 5), Item(3, 7)), 5)
        self.assertEqual(repair(instance, (1, 0)), (1, 0))

    def test_dp_known_instance(self):
        instance = KnapsackInstance(
            (Item(2, 3), Item(3, 4), Item(4, 8), Item(5, 8)), 8
        )
        solution = solve_dp(instance)
        self.assertEqual(solution.total_value, 12)
        self.assertTrue(is_feasible(instance, solution))

    def test_dp_matches_brute_force_on_small_random_instances(self):
        for seed in range(20):
            instance = generate_instance(8, "uncorrelated", seed=seed, max_weight=12)
            dp_solution = solve_dp(instance)
            best = 0
            for genes in itertools.product((0, 1), repeat=instance.n):
                candidate = evaluate(instance, genes)
                if is_feasible(instance, candidate):
                    best = max(best, candidate.total_value)
            self.assertEqual(dp_solution.total_value, best, msg=f"seed={seed}")

    def test_dp_reconstruction_is_feasible_and_consistent(self):
        rng = random.Random(17)
        items = tuple(Item(rng.randint(1, 10), rng.randint(1, 20)) for _ in range(15))
        instance = KnapsackInstance(items, 37)
        solution = solve_dp(instance)
        recomputed = evaluate(instance, solution.genes)
        self.assertEqual(solution, recomputed)
        self.assertTrue(is_feasible(instance, solution))

    def test_dp_memory_guard(self):
        instance = KnapsackInstance((Item(1, 1), Item(2, 2)), 100)
        with self.assertRaises(ValueError):
            solve_dp(instance, max_cells=10)

    def test_greedy_is_feasible(self):
        instance = KnapsackInstance((Item(4, 10), Item(3, 7), Item(2, 5)), 5)
        solution = greedy_density(instance)
        self.assertTrue(is_feasible(instance, solution))

    def test_relative_gap_rejects_value_above_optimum(self):
        from knapsack_ga.model import relative_gap

        self.assertEqual(relative_gap(100, 90), 10.0)
        with self.assertRaises(ValueError):
            relative_gap(100, 101)


if __name__ == "__main__":
    unittest.main()
