import unittest

from knapsack_ga.generators import CORRELATION_TYPES, generate_instance


class GeneratorTests(unittest.TestCase):
    def test_same_seed_gives_same_instance(self):
        first = generate_instance(25, "weakly", seed=123)
        second = generate_instance(25, "weakly", seed=123)
        self.assertEqual(first, second)

    def test_all_correlation_types_produce_positive_items(self):
        for correlation in CORRELATION_TYPES:
            instance = generate_instance(20, correlation, seed=7)
            self.assertEqual(instance.n, 20)
            self.assertTrue(all(item.weight > 0 and item.value > 0 for item in instance.items))
            self.assertGreaterEqual(instance.capacity, 1)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            generate_instance(0)
        with self.assertRaises(ValueError):
            generate_instance(10, "unknown")
        with self.assertRaises(ValueError):
            generate_instance(10, capacity_ratio=0)


if __name__ == "__main__":
    unittest.main()
