"""Regression checks for calendar coverage, forcing signs and GWP100 units."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from contrails import run_contrails, summarize_contrails


MISSION = {"route": "LHR-BOS", "dataset_code_per_v3": "ATLANTIC", "annual_one_way_flights": 730}


def write_reference_year(directory):
    for month in range(1, 13):
        start = np.datetime64(f"2019-{month:02d}")
        stop = start + np.timedelta64(1, "M")
        time = np.arange(start, stop, dtype="datetime64[D]")
        forcing = np.full(time.size, {1: 2e12, 2: -3e12}.get(month, 0.0))
        np.savez(directory / f"ATLANTIC_{month:02d}.npz", time=time, ef=forcing,
                 distance_in_km=5000.0, waypoints=[[-0.45, 51.5], [-71, 42.4]])


class ContrailChecks(unittest.TestCase):
    def test_signs_calendar_weighting_annualisation_and_outputs(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_reference_year(directory)
            output = directory / "outputs"
            result = run_contrails(MISSION, directory, output)
            self.assertEqual(result["sampled_legs"], 365)
            self.assertEqual(result["sampled_flight_counts"], {"warming": 31, "cooling": 28, "zero": 306})
            self.assertEqual(result["expected_annual_flight_counts"], {"warming": 62, "cooling": 56, "zero": 612})
            self.assertAlmostEqual(result["flight_percentages"]["cooling"], 100 * 28 / 365)
            # January adds 62 TJ and February subtracts 84 TJ in the reference year.
            self.assertAlmostEqual(result["annual_energy_forcing_j"] / 1e12, -44)
            self.assertAlmostEqual(result["mean_energy_forcing_j_per_flight_km"], -22e12 / (365 * 5000))
            expected_tco2e = -44e12 * 0.42 / (8.8e-14 * 5.1e14 * 31_536_000 * 1000)
            self.assertAlmostEqual(result["annual_contrail_gwp100_tco2e"], expected_tco2e)
            self.assertEqual(json.loads((output / "contrails.json").read_text()), result)
            with (output / "contrails_monthly.csv").open(newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 12)
            self.assertTrue((output / "Contrails.png").read_bytes().startswith(b"\x89PNG"))

    def test_duplicate_day_is_rejected(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_reference_year(directory)
            february = directory / "ATLANTIC_02.npz"
            with np.load(february, allow_pickle=False) as archive:
                fields = {name: archive[name] for name in archive.files}
            fields["time"][-1] = fields["time"][-2]
            np.savez(february, **fields)
            with self.assertRaisesRegex(ValueError, "one departure per calendar day of 2019-02"):
                summarize_contrails(MISSION, directory)

    def test_missing_december_does_not_create_partial_annual_results(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_reference_year(directory)
            (directory / "ATLANTIC_12.npz").unlink()
            output = directory / "outputs"
            with self.assertRaisesRegex(ValueError, "ATLANTIC_12.npz"):
                run_contrails(MISSION, directory, output)
            self.assertFalse(output.exists())
