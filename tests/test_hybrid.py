import time
import unittest
from knapsack_ga.genetic import GAConfig, run_ga
from knapsack_ga.generators import generate_instance
from knapsack_ga.hybrid import polish, run_hybrid
from knapsack_ga.model import Item, KnapsackInstance, evaluate, is_feasible, solve_dp


class HybridTests(unittest.TestCase):
    def test_fill_and_swap(self):
        inst = KnapsackInstance((Item(3, 5), Item(4, 8), Item(1, 2)), 5)
        start = evaluate(inst, (1, 0, 0))
        result, swaps, checks = polish(inst, start)
        self.assertEqual(result.total_value, 10)
        self.assertEqual(swaps, 1)
        self.assertGreater(checks, 0)
        self.assertTrue(is_feasible(inst, result))

    def test_non_decreasing_and_deterministic(self):
        for seed in range(5):
            inst = generate_instance(30, 'strongly', seed=seed)
            cfg = GAConfig(population_size=10, max_evaluations=100, initialization='greedy_mixed', crossover='uniform', seed=seed)
            baseline = run_ga(inst, cfg)
            hybrid = run_hybrid(inst, cfg)
            self.assertEqual(baseline.best, hybrid.ga.best)
            self.assertEqual(hybrid.ga.evaluations, 100)
            self.assertGreaterEqual(hybrid.best.total_value, baseline.best.total_value)
            self.assertLessEqual(hybrid.best.total_value, solve_dp(inst).total_value)
            self.assertTrue(is_feasible(inst, hybrid.best))
            self.assertEqual(hybrid.best, run_hybrid(inst, cfg).best)

    def test_expired_deadline_initialization(self):
        inst = generate_instance(20, seed=3)
        cfg = GAConfig(population_size=10, max_evaluations=1000)
        result = run_ga(inst, cfg, deadline=time.perf_counter()-1)
        self.assertEqual(result.evaluations, 10)
        self.assertEqual(result.generations, 0)
        self.assertEqual(polish(inst, result.best, deadline=time.perf_counter()-1), (result.best, 0, 0))

    def test_zero_capacity(self):
        inst = KnapsackInstance((Item(2, 4),), 0)
        result, swaps, _ = polish(inst, evaluate(inst, (0,)))
        self.assertEqual((result.total_value, swaps), (0, 0))
