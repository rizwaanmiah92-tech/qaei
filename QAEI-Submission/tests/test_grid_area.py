"""Independent conservation check for the emissions-grid area calculation."""

import math
import unittest

import numpy as np

from audit_inputs import regular_global_cell_areas_m2


class GridAreaChecks(unittest.TestCase):
    def test_global_area_and_uniform_flux_integral(self):
        areas = regular_global_cell_areas_m2(np.arange(-89.5, 90),
                                           np.arange(-179.5, 180))
        sphere_area = 4 * math.pi * 6_371_000 ** 2
        self.assertAlmostEqual(float(areas.sum()) / sphere_area, 1.0, places=12)
        # A uniform 1 kg/(m2 s) flux for 1 s must integrate to Earth's area in kg.
        self.assertAlmostEqual(float(np.sum(np.ones((180, 360)) * areas))
                               / sphere_area, 1.0, places=12)

    def test_another_grid_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            regular_global_cell_areas_m2(np.arange(-89, 90, 2),
                                        np.arange(-179, 180, 2))


if __name__ == "__main__":
    unittest.main()
