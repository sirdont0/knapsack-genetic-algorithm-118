import csv
import json
import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

from knapsack_ga.experiments import run_pilot


class ExperimentPipelineTests(unittest.TestCase):
    def test_pilot_writes_reproducibility_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory)
            counts = run_pilot(
                output,
                seeds=range(1),
                sizes=(12,),
                correlations=("uncorrelated",),
                population_size=8,
                max_evaluations=24,
                capacity_ratio=0.25,
                baseline_repeats=2,
            )
            self.assertEqual(counts["instances"], 1)
            self.assertEqual(counts["runs"], 6)
            for filename in (
                "runs.csv",
                "summary.csv",
                "convergence.csv",
                "baselines.csv",
                "instances.json",
                "manifest.json",
                "gap_by_variant.svg",
                "greedy_gap_by_instance.svg",
                "convergence.svg",
            ):
                self.assertTrue((output / filename).exists(), filename)
            instances = json.loads((output / "instances.json").read_text(encoding="utf-8"))
            self.assertEqual(len(instances), 1)
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema_version"], 2)
            self.assertIn("generator", manifest)
            with (output / "runs.csv").open(encoding="utf-8") as handle:
                runs = list(csv.DictReader(handle))
            self.assertTrue(runs)
            self.assertNotIn(b"\r\n", (output / "runs.csv").read_bytes())
            self.assertIn("feasible_found", runs[0])
            self.assertTrue(all(row["feasible_found"] in {"0", "1"} for row in runs))
            with (output / "summary.csv").open(encoding="utf-8") as handle:
                summary = list(csv.DictReader(handle))
            self.assertIn("feasible_run_rate_pct", summary[0])
            self.assertIn("no_feasible_runs", summary[0])
            ET.parse(output / "greedy_gap_by_instance.svg")


if __name__ == "__main__":
    unittest.main()
