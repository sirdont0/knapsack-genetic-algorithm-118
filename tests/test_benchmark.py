import csv
import json
import tempfile
import unittest
from pathlib import Path

from knapsack_ga.benchmark import parse_kp, run_external


class BenchmarkTests(unittest.TestCase):
    def test_profit_weight_order_and_validation(self):
        instance = parse_kp(b"2\n3\n\n8 2\n4 3\n", "example")
        self.assertEqual((instance.items[0].value, instance.items[0].weight), (8, 2))
        with self.assertRaises(ValueError):
            parse_kp(b"2 3 8 2", "short")
        with self.assertRaises(ValueError):
            parse_kp(b"1 3 8 0", "zero weight")

    def test_small_paired_experiment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "test.kp").write_bytes(b"3\n4\n5 2\n7 3\n3 1\n")
            output = root / "out"
            counts = run_external(root, output, paths=("test.kp",), seeds=(0, 1),
                                  population_size=4, max_evaluations=12, repeats=1)
            self.assertEqual(counts, {"instances": 1, "runs": 20})
            with (output / "runs.csv").open() as handle:
                runs = list(csv.DictReader(handle))
            self.assertTrue(all(int(r["ga_value"]) <= 10 for r in runs))
            self.assertTrue(all(int(r["evaluations"]) == 12 for r in runs))
            self.assertEqual(len(json.loads((output / "manifest.json").read_text())["inputs"]), 1)
            with (output / "factor_effects.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 6)
