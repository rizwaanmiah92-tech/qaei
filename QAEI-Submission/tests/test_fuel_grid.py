"""Check distance allocation, grid conventions and the exported fuel map."""

import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from fuel_grid import CELL_AREA_KM2, grid_cruise_fuel
from mission import cruise_mission


class FuelGridChecks(unittest.TestCase):
    def test_equatorial_cells_receive_their_distance_fractions(self):
        mission = cruise_mission((0, -0.5), (0, 1.5), 0.78, 216.65)
        mission.update(origin_lat_lon_deg=(0, -0.5), destination_lat_lon_deg=(0, 1.5),
                       one_way_distance_km=mission['distance_m'] / 1000)
        step = mission['distance_m'] / 99.5  # Round up to 100 segments.
        grid = grid_cruise_fuel(mission, 1_200, 11_000, max_segment_m=step)
        np.testing.assert_array_equal(np.argwhere(grid.annual_fuel_kg > 0),
                                      [[90, 179], [90, 180], [90, 181]])
        np.testing.assert_allclose(grid.annual_fuel_kg[90, 179:182], [300, 600, 300])
        self.assertEqual((grid.altitude_lower_m, grid.altitude_upper_m), (11_000, 11_100))
        self.assertAlmostEqual(float(grid.one_way_distance_km.sum()), mission['one_way_distance_km'])
        self.assertAlmostEqual(float((grid.annual_fuel_kg_km2 * CELL_AREA_KM2).sum()), 1_200)

    def test_track_crosses_the_antimeridian_on_the_short_arc(self):
        origin, destination = (0, 179.75), (0, -179.75)
        distance_m = cruise_mission(origin, destination, 0.78, 216.65)['distance_m']
        mission = {'origin_lat_lon_deg': origin, 'destination_lat_lon_deg': destination,
                   'one_way_distance_km': distance_m / 1000}
        grid = grid_cruise_fuel(mission, 1_000, 10_950)
        np.testing.assert_array_equal(np.argwhere(grid.annual_fuel_kg > 0), [[90, 0], [90, 359]])
        self.assertAlmostEqual(float(grid.annual_fuel_kg.sum()), 1_000)
        self.assertEqual(grid.altitude_lower_m, 10_900)

    def test_cli_writes_the_legacy_fuel_grid_and_map(self):
        source = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'data/Emissions').mkdir(parents=True)
            (root / 'data/GC_Output').mkdir()
            subprocess.run(
                [sys.executable, str(source / 'main.py'), 'data', '--emissions-config',
                 str(source / 'legacy_cruise_assumptions.json'), '--fuel-grid-dir', 'fuel'],
                cwd=root, env={**os.environ, 'MPLBACKEND': 'Agg'},
                check=True, capture_output=True, text=True,
            )
            result = json.loads((root / 'Working_Results/mission_summary.json').read_text())
            mission = result['missions'][0]
            annual = mission['cruise_emissions']['annual']['fuel_burn_kg']
            with (root / 'fuel/fuel_grid.csv').open(encoding='utf-8', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({(r['altitude_lower_m'], r['altitude_upper_m']) for r in rows},
                             {('11000', '11100')})
            self.assertTrue(math.isclose(sum(float(r['annual_fuel_kg']) for r in rows),
                                         annual, rel_tol=1e-12))
            self.assertTrue(math.isclose(sum(float(r['one_way_distance_km']) for r in rows),
                                         mission['one_way_distance_km'], rel_tol=1e-12))
            self.assertTrue(math.isclose(sum(float(r['cell_area_km2']) * float(r['annual_fuel_kg_km2'])
                                             for r in rows), annual, rel_tol=1e-12))
            self.assertEqual((root / 'fuel/Fuelburn.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


if __name__ == '__main__':
    unittest.main()
