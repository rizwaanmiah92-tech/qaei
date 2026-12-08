"""Regression checks for tutorial units, population weighting, SAF and the brief's CLI."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from basic_results import run_basic_impacts
from impacts import compare_fuels, o3_to_morts, pm25_to_morts, population_weighted_mean, read_population


PROJECT = Path(__file__).resolve().parents[1]
MISSION = {"aircraft": "Test aircraft", "route": "A-B", "seats_given": 100,
           "annual_distance_km": 20_000, "annual_one_way_flights": 10}
CONTRAILS = {"route": "A-B", "annual_one_way_flights": 10, "reference_year": 2019,
             "annual_contrail_gwp100_tco2e": -3.0, "flight_percentages": {"warming": 20, "cooling": 60, "zero": 20}}
ANNUAL = {"co2_kg": 3160.0, "nox_kg_no2_basis": 1000.0, "fuel_burn_kg": 1000.0,
          "nvpm_number_particles": 600.0, "nvpm_mass_kg": 0.3, "so2_kg": 1.0, "sulphate_kg": 0.1}


class ImpactChecks(unittest.TestCase):
    def test_worked_slide_examples(self):
        # Tutorial 4 slides 6–7 and 13–14 use rounded exposures and population.
        self.assertAlmostEqual(pm25_to_morts(0.012 / 1000, 5.3e9), 4.5, delta=0.1)
        self.assertAlmostEqual(o3_to_morts(0.0002, 5.3e9), 6.8, delta=0.1)
        self.assertAlmostEqual((262 + 48.6 - 0.91) * 1000 * 226, 70e6, delta=0.1e6)

    def test_health_weights_units_signs_and_saf(self):
        # Weights of 3:1 produce -10 ppbv and +1 ug/m3 from the two signed map fields.
        people = np.array([750_000.0, 250_000.0])
        report = compare_fuels(MISSION, ANNUAL, 0.4, CONTRAILS,
                               [-20_000, 20_000], [2000, -2000], people)
        bau, saf = report["bau"], report["saf"]
        self.assertAlmostEqual(bau["population_weighted_ozone_change_ppbv"], -10.0)
        self.assertAlmostEqual(bau["population_weighted_pm25_change_ug_m3"], 1.0)
        self.assertAlmostEqual(bau["attributable_deaths_per_year"]["ozone"], 650_000 * 0.00049 * (1 / 1.14 - 1))
        self.assertAlmostEqual(bau["attributable_deaths_per_year"]["pm25"], 650_000 * 0.007 * 0.01)
        self.assertAlmostEqual(saf["attributable_deaths_per_year"]["pm25"], 650_000 * 0.007 * (1.01 ** 0.95 - 1))
        self.assertEqual(bau["annual_gwp100_tco2e"], {"co2": 3.16, "nox": 34.7, "contrails": -3.0})
        self.assertEqual(bau["annual_climate_cost_usd_2024"]["contrails"], -678.0)
        self.assertEqual(saf["annual_gwp100_tco2e"]["contrails"], -3.0)
        self.assertEqual(saf["annual_cruise_inventory"]["nvpm_number_particles"], 300.0)
        self.assertIsNone(saf["annual_cruise_inventory"]["nvpm_mass_kg"])
        self.assertEqual(saf["annual_cruise_inventory"]["so2_kg"], 0.0)
        self.assertEqual(saf["global_ozone_change_tg"], 0.4 * 0.95)
        self.assertEqual(report["annual_available_seat_km"], 2_000_000)
        expected_vsl = 7.4e6 * 1.49 * 1.86 ** 0.7
        self.assertAlmostEqual(bau["annual_health_cost_usd_2024"]["pm25"], 45.5 * expected_vsl, delta=0.001)
        fuel = report["fuel_comparison"]
        self.assertAlmostEqual(fuel["incremental_fuel_spend_usd_2024"], 734 * 1.0824)
        self.assertAlmostEqual(fuel["net_benefit_after_premium_usd_2024"],
                               fuel["avoided_environmental_damage_usd_2024"] - 734 * 1.0824)

    def test_zero_and_tiny_perturbations(self):
        report = compare_fuels(MISSION, dict.fromkeys(ANNUAL, 0.0), 0.0,
                               {**CONTRAILS, "annual_contrail_gwp100_tco2e": 0}, [0], [0], [50])
        for fuel in ("bau", "saf"):
            self.assertEqual(report[fuel]["total_environmental_cost_usd_2024"], 0)
            self.assertEqual(report[fuel]["attributable_deaths_per_year"], {"ozone": 0, "pm25": 0})
        self.assertIsNone(report["fuel_comparison"]["break_even_premium_usd_2024_per_kg"])
        self.assertGreater(pm25_to_morts(1e-20, 1e9), 0)
        self.assertLess(o3_to_morts(-1e-20, 1e9), 0)

    def test_invalid_grid_or_weights_raise(self):
        with self.assertRaises(ValueError):
            population_weighted_mean([1, 2], [0, 0])
        with self.assertRaises(ValueError):
            population_weighted_mean([1, 2], [[1, 2]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "population.nc"
            ones = np.ones((1, 6, 48, 48))
            with h5py.File(path, "w") as f:
                f["pop"] = ones
                f["pop_per_m2"] = ones
            self.assertEqual(read_population(path, ones[0]).shape, (6, 48, 48))
            with self.assertRaisesRegex(ValueError, "cell areas"):
                read_population(path, ones[0] * 10)
            with h5py.File(path, "r+") as f:
                f["pop"][0, 0, 0, 0] = -1
            with self.assertRaisesRegex(ValueError, "non-negative"):
                read_population(path, ones[0])

    def test_incomplete_composition_cannot_reuse_last_run(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Complete Set 2"):
                run_basic_impacts(MISSION, ANNUAL, {"status": "pending", "issues": ["Missing baseline."]},
                                  CONTRAILS, population_path=directory, fuel_grid_dir=directory,
                                  composition_dir=directory, results_dir=directory / "Results_Basic")
            self.assertFalse((directory / "Results_Basic").exists())

    def test_brief_entry_point_with_bundled_data(self):
        with TemporaryDirectory(prefix="QAEI Basic 4 ") as tmp:
            root = Path(tmp)
            subprocess.run([sys.executable, str(PROJECT / "main.py"), str(PROJECT / "data")],
                           cwd=root, env={**os.environ, "MPLBACKEND": "Agg"},
                           check=True, capture_output=True, text=True)
            results = root / "Results_Basic"
            for name in ("Fuelburn.png", "Ozone.png", "PM.png"):
                self.assertTrue((results / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            report = json.loads((results / "impacts.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(report["population_2015"] / 1e9, 7.3493205583, places=8)
            bau = report["bau"]
            self.assertAlmostEqual(bau["attributable_deaths_per_year"]["ozone"], 1.337856607, places=8)
            self.assertAlmostEqual(bau["attributable_deaths_per_year"]["pm25"], 1.498422947, places=8)
            self.assertAlmostEqual(bau["total_annual_gwp100_tco2e"], 38972.108506, places=5)
            self.assertAlmostEqual(bau["total_environmental_cost_usd_2024"], 57094236.1166, places=3)
            self.assertTrue(math.isclose(sum(report["flight_percentages"].values()), 100.0))
            text = (results / "numerical.dat").read_text(encoding="utf-8")
            self.assertIn("Ozone respiratory mortality [expected deaths/year]", text)
            self.assertIn("Climate impact, total [t CO2e/year, GWP100]", text)
            self.assertIn("Break-even additional price", text)

            advanced_dir = root / "Results_Advanced"
            advanced = json.loads((advanced_dir / "impacts.json").read_text(encoding="utf-8"))
            for name in ("Fuelburn.png", "Ozone.png", "PM.png"):
                self.assertEqual((advanced_dir / name).read_bytes(), (results / name).read_bytes())
            self.assertTrue((advanced_dir / "SAF_break_even.png").read_bytes().startswith(b"\x89PNG"))
            self.assertIn("Paired Monte Carlo", (advanced_dir / "numerical.dat").read_text(encoding="utf-8"))
            self.assertAlmostEqual(advanced["bau"]["annual_gwp100_tco2e"]["nox"], 4841.73967, places=4)
            self.assertAlmostEqual(advanced["bau"]["attributable_deaths_per_year"]["pm25"], 0.8774730, places=6)
            self.assertAlmostEqual(advanced["fuel_comparison"]["net_benefit_after_premium_usd_2024"],
                                   -7000852.15, delta=0.01)
            cases = advanced["uncertainty"]["discount_scenarios"]
            self.assertEqual([c["discount_rate_percent"] for c in cases], [1.5, 2.0, 2.5])
            central = cases[1]
            self.assertEqual(central["scc_usd_2024_per_tonne"], 226)
            self.assertLess(central["net_benefit_usd_per_year"]["p97.5"], 0)
            cost = advanced["fuel_comparison"]["incremental_fuel_spend_usd_2024"]
            for q in ("p2.5", "median", "p97.5"):
                self.assertAlmostEqual(central["net_benefit_usd_per_year"][q] + cost,
                                       central["avoided_total_damage_usd_per_year"][q], places=6)
                # The same draws at all rates imply exactly the shift in avoided climate cost.
                self.assertAlmostEqual(cases[0]["net_benefit_usd_per_year"][q] - cases[2]["net_benefit_usd_per_year"][q],
                                       cases[0]["avoided_climate_damage_usd_per_year"] - cases[2]["avoided_climate_damage_usd_per_year"],
                                       places=6)


if __name__ == "__main__":
    unittest.main()
