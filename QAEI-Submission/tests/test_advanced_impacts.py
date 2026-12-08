"""Unit conversions, spatial health response and paired uncertainty for advanced Set 4."""

import math
import unittest

import numpy as np

from advanced_impacts import (
    VSL_WEIBULL_SCALE, VSL_WEIBULL_SHAPE, cruise_nox_factor, evaluate_set4, gridded_deaths,
)
from fuel_grid import CruiseFuelGrid
from impacts import VSL_USD_2024, compare_fuels


class AdvancedImpactChecks(unittest.TestCase):
    def test_response_is_summed_after_applying_cell_risks(self):
        # Equal and opposite 10-unit changes do not cancel after exponentiation.
        slope = math.log(1.1) / 10
        deaths = gridded_deaths([slope, 0], np.array([10, -10, 50]), np.array([50, 50, 0]))
        self.assertAlmostEqual(deaths[0], 50 * (1.1 + 1/1.1 - 2))
        self.assertEqual(deaths[1], 0)

    def test_geographic_weights_and_nitrogen_conversion(self):
        mass = np.zeros((180, 360))
        mass[129, 25], mass[130, 26] = 25, 75  # respectively 39.5°N and 40.5°N
        grid = CruiseFuelGrid(11_000, mass, mass)
        factor, bands = cruise_nox_factor(grid, 100)
        self.assertEqual([b["fuel_fraction"] for b in bands], [0.25, 0.75])
        self.assertAlmostEqual(factor, (0.25 * 189 + 0.75 * 101) * 14 / 46)
        with self.assertRaisesRegex(ValueError, "inventory"):
            cruise_nox_factor(grid, 90)
        mass[0, 0] = 1
        with self.assertRaisesRegex(ValueError, "latitudes"):
            cruise_nox_factor(grid, 101)

    def test_weibull_reproduces_the_epa_moments_after_currency_adjustment(self):
        mean = VSL_WEIBULL_SCALE * math.gamma(1 + 1/VSL_WEIBULL_SHAPE)
        second_moment = VSL_WEIBULL_SCALE**2 * math.gamma(1 + 2/VSL_WEIBULL_SHAPE)
        self.assertAlmostEqual(mean / VSL_USD_2024, 1.0)
        self.assertAlmostEqual(math.sqrt(second_moment - mean**2) / mean, 4.7/7.4)

    def test_zero_pollution_difference_cancels_in_every_draw_at_all_rates(self):
        mission = {"route": "test", "aircraft": "test", "annual_distance_km": 5000,
                   "seats_given": 100, "annual_one_way_flights": 2}
        inventory = {"fuel_burn_kg": 100, "co2_kg": 316, "nox_kg_no2_basis": 0,
                     "nvpm_number_particles": 0, "nvpm_mass_kg": 0, "sulphate_kg": 0, "so2_kg": 0}
        contrails = {"reference_year": 2019, "flight_percentages": {"zero": 100},
                     "annual_contrail_gwp100_tco2e": -10}
        counts = np.array([30, 80])
        zero = np.zeros(2)
        basic = compare_fuels(mission, inventory, 0, contrails, zero, zero, counts)
        mass = np.zeros((180, 360))
        mass[140, 100] = 100
        report, thresholds = evaluate_set4(basic, CruiseFuelGrid(11_000, mass, mass),
                                          zero, zero, counts, draws=101)
        self.assertTrue(np.all(thresholds == 0))
        premium = basic["fuel_comparison"]["incremental_fuel_spend_usd_2024"]
        for scenario in report["uncertainty"]["discount_scenarios"]:
            self.assertEqual(set(scenario["net_benefit_usd_per_year"].values()), {-premium})
            self.assertEqual(scenario["bau_damage_usd_per_year"], scenario["saf_damage_usd_per_year"])
            self.assertEqual(scenario["positive_net_draws"], 0)
        self.assertIsNone(report["fuel_comparison"]["break_even_vsl_at_central_risks_usd_2024"])
