"""Check source interpretation, mission scaling and the executable entry point."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mission import cruise_mission, dms_to_degrees, load_data, scenario_mission


class MissionChecks(unittest.TestCase):
    def test_west_longitudes_and_dms_conversion(self):
        self.assertAlmostEqual(dms_to_degrees(0, 30, 0, "W"), -0.5)
        self.assertAlmostEqual(dms_to_degrees(51, 28, 39, "N"), 51.4775)
        with self.assertRaises(ValueError):
            dms_to_degrees(90, 1, 0, "N")

    def test_v3_dataset_mapping_replaces_the_preliminary_mapping(self):
        scenarios = load_data()["scenarios"]
        self.assertEqual(scenarios["budget"]["dataset_code_v3"], "EUR")
        self.assertEqual(scenarios["premium"]["dataset_code_v3"], "LONG")
        self.assertEqual(scenarios["legacy"]["dataset_code_v3"], "ATLANTIC")

    def test_a_round_trip_is_two_flights_and_passengers_are_a_mean(self):
        r = scenario_mission(load_data(), "legacy")
        self.assertEqual(r["annual_one_way_flights"], 730)
        self.assertAlmostEqual(r["annual_distance_km"], r["one_way_distance_km"] * 730)
        self.assertAlmostEqual(r["mean_passengers_per_flight"], 164.8)

    def test_missing_temperature_does_not_become_a_zero_flight_time(self):
        r = scenario_mission(load_data(), "legacy")
        self.assertNotIn("one_way_cruise_time_h", r)
        self.assertNotIn("true_airspeed_m_s", r)

    def test_time_responds_to_temperature_and_route_is_symmetric(self):
        first = cruise_mission((0, 0), (0, 90), 0.8, 200)
        warmer = cruise_mission((0, 90), (0, 0), 0.8, 800)
        self.assertAlmostEqual(first["true_airspeed_m_s"], 226.7774, places=4)
        self.assertAlmostEqual(first["distance_m"], warmer["distance_m"])
        self.assertAlmostEqual(warmer["true_airspeed_m_s"], first["true_airspeed_m_s"] * 2)
        self.assertAlmostEqual(warmer["flight_time_s"], first["flight_time_s"] / 2)

    def test_main_runs_from_another_directory(self):
        script = Path(__file__).resolve().parents[1] / "main.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/Emissions").mkdir(parents=True)
            (root / "data/GC_Output").mkdir()
            process = subprocess.run(
                [sys.executable, str(script), "data", "--scenario", "legacy", "--output", "result.json"],
                cwd=root, capture_output=True, text=True, check=True,
            )
            result = json.loads((root / "result.json").read_text())
            self.assertEqual(len(result["missions"]), 1)
            self.assertIn("Mission-stage checkpoint only", process.stdout)
            self.assertFalse((root / "Results_Basic/numerical.dat").exists())


if __name__ == "__main__":
    unittest.main()
