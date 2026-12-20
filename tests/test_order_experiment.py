import csv
import math
import tempfile
import unittest
from collections import Counter
from fractions import Fraction
from pathlib import Path

from knapsack_ga.generators import generate_instance
from knapsack_ga.model import Item, KnapsackInstance, relative_gap, solve_dp
from knapsack_ga.order_experiment import (
    FOLLOWUP_ORDERS, METHODS, ORDERS, item_orders, paired_effects, run,
)


class OrderExperimentTests(unittest.TestCase):
    def test_orders_preserve_items_capacity_and_optimum(self):
        instance = generate_instance(32, "weakly", capacity_ratio=0.25, seed=18)
        orders = item_orders(instance, seed=42)
        self.assertEqual(tuple(orders), ORDERS)
        self.assertEqual(orders, item_orders(instance, seed=42))
        optimum = solve_dp(instance).total_value
        for variant in orders.values():
            self.assertEqual(Counter(variant.items), Counter(instance.items))
            self.assertEqual(variant.capacity, instance.capacity)
            self.assertEqual(solve_dp(variant).total_value, optimum)
        self.assertEqual(orders["original"], instance)
        density = [Fraction(item.value, item.weight) for item in orders["density"].items]
        self.assertEqual(density, sorted(density))
        self.assertNotEqual(orders["shuffle_1"], orders["shuffle_2"])

    def test_pairing_keeps_order_and_seed_fixed(self):
        rows = [
            dict(instance="a", order=order, crossover=method, run_seed=seed, gap_pct=gap)
            for order, seed, method, gap in (
                ("density", 0, "one_point", 1.5), ("shuffle_1", 0, "one_point", 4.5),
                ("density", 1, "uniform", 1.0), ("density", 1, "one_point", 0.0),
                ("shuffle_1", 0, "uniform", 2.0), ("density", 0, "uniform", 0.5),
            )
        ]
        self.assertEqual(paired_effects(rows), {"density": {"a": [1.0, -1.0]},
                                                "shuffle_1": {"a": [2.5]}})

    def test_small_run_writes_balanced_valid_results(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = run(output, inputs_per_class=1, repeats=2, population_size=10, evaluations=30)
            with (output / "runs.csv").open() as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(result["runs"], 48)
        counts = Counter((r["instance"], r["order"], r["run_seed"], r["crossover"]) for r in rows)
        self.assertEqual(len(counts), 48)
        self.assertTrue(all(count == 1 for count in counts.values()))
        self.assertEqual({r["crossover"] for r in rows}, set(METHODS))
        for r in rows:
            self.assertLessEqual(int(r["weight"]), int(r["capacity"]))
            self.assertLessEqual(int(r["value"]), int(r["optimum"]))
            self.assertEqual(int(r["evaluations"]), 30)
            self.assertTrue(math.isclose(float(r["gap_pct"]),
                                         relative_gap(int(r["optimum"]), int(r["value"]))))
        self.assertEqual(sum(result["results"]["shuffled"]["uniform_wins_ties_losses"]), 12)


    def test_followup_reverses_and_alternates_density_order(self):
        for size in (4, 5):
            with self.subTest(size=size):
                instance = KnapsackInstance(tuple(Item(1, k) for k in range(size, 0, -1)), 3)
                orders = item_orders(instance, seed=42, followup=True)
                self.assertEqual(tuple(orders), FOLLOWUP_ORDERS)
                self.assertEqual(orders["reverse_density"].items, orders["density"].items[::-1])
                expected = [1, size, 2, size - 1]
                if size == 5:
                    expected.append(3)
                self.assertEqual([item.value for item in orders["alternating_density"].items], expected)
                for variant in orders.values():
                    self.assertEqual(Counter(variant.items), Counter(instance.items))
                    self.assertEqual(solve_dp(variant).total_value, solve_dp(instance).total_value)

    def test_followup_uses_separate_inputs_and_reports_paired_contrasts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            options = dict(inputs_per_class=1, repeats=2, population_size=10, evaluations=30)
            run(output / "first", **options)
            result = run(output / "second", followup=True, **options)
            with (output / "first" / "runs.csv").open() as stream:
                first_seeds = {int(row["instance_seed"]) for row in csv.DictReader(stream)}
            with (output / "second" / "runs.csv").open() as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual(len(rows), 48)
        self.assertTrue(first_seeds.isdisjoint(int(row["instance_seed"]) for row in rows))
        self.assertEqual(Counter(row["order"] for row in rows), Counter(dict.fromkeys(FOLLOWUP_ORDERS, 12)))
        group = result["results"]
        for order in FOLLOWUP_ORDERS[1:]:
            for method in METHODS:
                expected = group[order][method]["mean_gap_pct"] - group["density"][method]["mean_gap_pct"]
                actual = group["layout_contrasts"][order][method]["mean_pp"]
                self.assertAlmostEqual(actual, expected)
