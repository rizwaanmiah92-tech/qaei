"""Focused scientific checks; run: python3 -m unittest discover -s tests -v."""

import math
import unittest

from practice_flight import (cruise_speed_m_s, example_results, fuel_budget,
                             great_circle_distance_m)


class ScientificChecks(unittest.TestCase):
    def test_equatorial_quarter_circumference(self):
        self.assertAlmostEqual(
            great_circle_distance_m(0, 0, 0, 90), math.pi * 6_371_000 / 2
        )

    def test_antipodal_and_dateline_routes(self):
        self.assertAlmostEqual(
            great_circle_distance_m(0, 0, 0, 180), math.pi * 6_371_000
        )
        self.assertAlmostEqual(
            great_circle_distance_m(0, 179, 0, -179), math.radians(2) * 6_371_000
        )

    def test_both_fuel_balance_and_reserve_definition(self):
        r = example_results()
        self.assertAlmostEqual(r["initial_fuel_loaded_kg"],
                               r["total_fuel_burn_kg"] + r["landing_reserve_kg"])
        self.assertAlmostEqual(r["landing_reserve_kg"],
                               0.10 * r["initial_fuel_loaded_kg"])
        self.assertAlmostEqual(r["cruise_start_mass_kg"] - r["cruise_end_mass_kg"],
                               r["cruise_fuel_burn_kg"])

    def test_breguet_energy_balance(self):
        r = example_results()
        # Check the original range equation rather than the rearranged solver.
        recovered_distance = 44e6 * 18 * 0.30 / 9.81 * math.log(
            r["cruise_start_mass_kg"] / r["cruise_end_mass_kg"]
        )
        self.assertAlmostEqual(recovered_distance, r["distance_km"] * 1000,
                               places=6)

    def test_unburned_reserve_produces_no_emissions(self):
        r = example_results()
        self.assertAlmostEqual(r["CO2_kg"], 3.16 * r["total_fuel_burn_kg"])
        self.assertLess(r["CO2_kg"], 3.16 * r["initial_fuel_loaded_kg"])

    def test_sulphur_mass_is_conserved(self):
        r = example_results()
        recovered_sulphur = r["SO2_kg"] * 32 / 64 + r["H2SO4_kg"] * 32 / 98
        self.assertAlmostEqual(recovered_sulphur, r["total_fuel_burn_kg"] * 600e-6)

    def test_isothermal_climb_matches_pressure_ratio(self):
        r = example_results()
        pressure_from_height = 30_742.1 * math.exp(
            -9.81 * r["part_d_isothermal_climb_m"] / ((8.314 / 0.02897) * 229.6)
        )
        self.assertAlmostEqual(pressure_from_height, r["part_d_end_pressure_hpa"] * 100)

    def test_zero_cruise_distance_still_preserves_phase_fuel_and_reserve(self):
        r = fuel_budget(0, 57_600, 1000, 500, 0.10, 18, 0.30, 44e6)
        self.assertEqual(r["cruise_fuel_burn_kg"], 0)
        self.assertEqual(r["total_fuel_burn_kg"], 1500)
        self.assertAlmostEqual(r["initial_fuel_loaded_kg"], 1500 / 0.9)

    def test_invalid_units_or_fractions_are_rejected(self):
        with self.assertRaises(ValueError):
            cruise_speed_m_s(0.84, -54)
        with self.assertRaises(ValueError):
            fuel_budget(1e6, 57_600, 1000, 500, 1.0, 18, 0.3, 44e6)


if __name__ == "__main__":
    unittest.main()
