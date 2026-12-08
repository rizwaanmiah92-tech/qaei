"""Regression checks for the tutorial method and the provisional legacy run."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from emissions import cruise_fuel_from_end_mass, log_log_emission_index


class CruiseEmissionsChecks(unittest.TestCase):
    def test_breguet_recovers_the_given_range_and_conserves_mass(self):
        distance_m = 5_239_609.038498575
        end_mass_kg = 69_680
        burn = cruise_fuel_from_end_mass(distance_m, end_mass_kg, 20, 43.2e6, 0.30)
        self.assertAlmostEqual(burn, 15_283.179491, places=6)
        recovered_range_m = 20 * 43.2e6 * 0.30 / 9.81 * math.log1p(burn / end_mass_kg)
        self.assertAlmostEqual(recovered_range_m, distance_m, places=6)
        self.assertEqual(cruise_fuel_from_end_mass(0, end_mass_kg, 20, 43.2e6, 0.30), 0)

    def test_log_interpolation_preserves_pairs_and_recovers_reference_knots(self):
        flows = [1.0, 0.1]
        indices = [100.0, 10.0]
        self.assertEqual(log_log_emission_index(0.1, flows, indices), 10.0)
        self.assertEqual(log_log_emission_index(1.0, flows, indices), 100.0)
        self.assertAlmostEqual(log_log_emission_index(math.sqrt(0.1), flows, indices), math.sqrt(1000))

    def test_interpolation_fails_for_an_unmodelled_interval(self):
        with self.assertRaisesRegex(ValueError, "outside the engine table"):
            log_log_emission_index(0.05, [0.1, 1.0], [10, 100])
        with self.assertRaisesRegex(ValueError, "zero emission index"):
            log_log_emission_index(0.5, [0.1, 1.0], [10, 0])

    def test_cli_reproduces_the_hand_calculation_and_counts_both_legs(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data/Emissions").mkdir(parents=True)
            (root / "data/GC_Output").mkdir()
            subprocess.run(
                [sys.executable, str(project / "main.py"), "data", "--emissions-config",
                 str(project / "legacy_cruise_assumptions.json"), "--output", "result.json"],
                cwd=root, capture_output=True, text=True, check=True,
            )
            mission = json.loads((root / "result.json").read_text())["missions"][0]
        emissions = mission["cruise_emissions"]
        leg = emissions["one_way"]
        self.assertEqual(mission["dataset_code_per_v3"], "ATLANTIC")
        self.assertEqual(mission["annual_one_way_flights"], 730)
        self.assertAlmostEqual(emissions["cruise_start_mass_kg"] - emissions["cruise_end_mass_kg"],
                               leg["fuel_burn_kg"])
        self.assertEqual(emissions["cruise_end_mass_kg"], 69_080)
        self.assertAlmostEqual(leg["fuel_burn_kg"], 15_151.579208, places=6)
        self.assertAlmostEqual(emissions["mean_fuel_flow_per_engine_kg_s"],
                               emissions["whole_aircraft_mean_fuel_flow_kg_s"] / 2)
        self.assertAlmostEqual(emissions["equivalent_reference_flow_per_engine_kg_s"], 0.5692034, places=6)
        self.assertAlmostEqual(emissions["nox_cruise_ei_g_kg_fuel"], 14.240627, places=5)
        self.assertAlmostEqual(leg["nox_kg_no2_basis"], 215.767981, places=5)
        self.assertAlmostEqual(leg["nvpm_mass_kg"], 0.0961826, places=6)
        self.assertAlmostEqual(leg["nvpm_number_particles"] / 1e18, 2.62760390, places=6)
        for name, quantity in leg.items():
            self.assertEqual(emissions["annual"][name], 730 * quantity)


if __name__ == "__main__":
    unittest.main()
