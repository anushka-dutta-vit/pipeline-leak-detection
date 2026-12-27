"""Unit tests for the pipeline simulator."""

import csv
from pathlib import Path
import tempfile
import unittest

from simulator import save_readings_csv, simulate_pipeline, summarize_readings


class SimulatorTests(unittest.TestCase):
    def test_row_count_and_reproducibility(self) -> None:
        run_a = simulate_pipeline(duration_hours=2.0, dt_seconds=10, seed=123, num_leaks=2)
        run_b = simulate_pipeline(duration_hours=2.0, dt_seconds=10, seed=123, num_leaks=2)
        self.assertEqual(len(run_a), 720)
        self.assertEqual(run_a, run_b)

    def test_different_seeds_differ(self) -> None:
        run_a = simulate_pipeline(duration_hours=4.0, dt_seconds=10, seed=1, num_leaks=2)
        run_b = simulate_pipeline(duration_hours=4.0, dt_seconds=10, seed=2, num_leaks=2)
        self.assertNotEqual(run_a, run_b)

    def test_leaks_and_non_leak_events_present_and_labeled(self) -> None:
        readings = simulate_pipeline(
            duration_hours=24.0,
            dt_seconds=10,
            seed=42,
            num_leaks=6,
            num_pump_changes=6,
            num_demand_changes=8,
        )
        event_types = {r.event_type for r in readings}
        self.assertIn("normal", event_types)
        self.assertIn("pump_change", event_types)
        self.assertIn("demand_change", event_types)
        self.assertTrue({"leak_small", "leak_medium", "leak_large"}.issubset(event_types))

        for r in readings:
            if r.event_type.startswith("leak_"):
                self.assertEqual(r.is_leak, 1)
                self.assertGreater(r.leak_rate, 0.0)
            else:
                self.assertEqual(r.is_leak, 0)
                self.assertEqual(r.leak_rate, 0.0)

        summary = summarize_readings(readings)
        self.assertGreater(summary["mean_flow_diff_leak"], summary["mean_flow_diff_no_leak"] + 1.0)

    def test_csv_roundtrip(self) -> None:
        readings = simulate_pipeline(duration_hours=1.0, dt_seconds=10, seed=7, num_leaks=1)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "test.csv"
            save_readings_csv(readings, csv_path)
            with csv_path.open("r", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), len(readings))
            self.assertEqual(
                list(rows[0].keys()),
                [
                    "timestamp",
                    "step",
                    "inlet_flow",
                    "outlet_flow",
                    "inlet_pressure",
                    "outlet_pressure",
                    "is_leak",
                    "leak_rate",
                    "event_type",
                ],
            )


if __name__ == "__main__":
    unittest.main()
