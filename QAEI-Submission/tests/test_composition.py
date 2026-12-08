"""Check Set 2 against analytic perturbations and exercise its entry point."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np

from composition import (
    C48_SHAPE, REFERENCE_NOX_KG_NO2_BASIS, calculate_response, read_c48_grid, run_composition,
)


MISSION = {"route": "LHR-BOS", "dataset_code_per_v3": "ATLANTIC"}


def synthetic_fields():
    baseline = {
        "mean_sfc_O3": np.full(C48_SHAPE, 3e-8),
        "mean_sfc_PM": np.full(C48_SHAPE, 8.0),
        "mean_global_O3": np.full((2, *C48_SHAPE), 2e6, dtype=np.float32),
        "cs_area": np.full(C48_SHAPE, 3.7e10),
    }
    case = {name: values.copy() for name, values in baseline.items()}
    case["mean_sfc_O3"][0, 0, :2] += [8e-10, -2e-10]
    case["mean_sfc_PM"][0, 0, :2] += [0.02, -0.01]
    case["mean_global_O3"][0, 0, 0, 0] += 4e6
    case["mean_global_O3"][1, 0, 0, 0] -= 1e6
    return case, baseline


def synthetic_grid_centres():
    angles = np.linspace(-np.pi / 4, np.pi / 4, 49)
    xy = np.tan((angles[1:] + angles[:-1]) / 2)
    u, v = np.meshgrid(xy, xy)
    one = np.ones_like(u)
    faces = np.array([
        [one, u, v], [-u, one, v], [-one, -u, v],
        [u, -one, v], [-v, u, one], [v, u, -one],
    ])
    x, y, z = np.moveaxis(faces, 1, 0)
    return np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.rad2deg(np.arctan2(y, x))


class CompositionChecks(unittest.TestCase):
    def test_signed_units_and_zero_source(self):
        case, baseline = synthetic_fields()
        response = calculate_response(case, baseline, 0.1 * REFERENCE_NOX_KG_NO2_BASIS)
        self.assertAlmostEqual(response.global_ozone_change_tg, 0.0003)
        np.testing.assert_allclose(response.surface_ozone_change_pptv[0, 0, :2], [80, -20])
        np.testing.assert_allclose(response.surface_pm25_change_ng_m3[0, 0, :2], [2, -1])

        zero = calculate_response(case, baseline, 0)
        self.assertEqual(zero.global_ozone_change_tg, 0)
        self.assertFalse(zero.surface_ozone_change_pptv.any())
        self.assertFalse(zero.surface_pm25_change_ng_m3.any())

    def test_mislabelled_files_leave_no_assessed_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            case_path, grid = root / "atlantic_data_v2.npz", root / "c48_grid.nc4"
            with h5py.File(case_path, "w") as data:
                data["nox"] = [1.0]
            case, _ = synthetic_fields()
            with grid.open("wb") as stream:
                np.savez(stream, **case)
            report = run_composition(MISSION, 28_100, case_path, None, grid, root / "out")
            self.assertEqual(report["nox_scale"], 0.001)
            self.assertEqual(report["status"], "Awaiting composition inputs")
            self.assertEqual(len(report["issues"]), 3)
            self.assertIn("HDF5", report["issues"][0])
            self.assertIn("coordinates", report["issues"][2])
            self.assertNotIn("global_ozone_change_tg", report)
            self.assertFalse((root / "out").exists())

    def test_valid_pair_can_calculate_burden_without_a_map_grid(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            case, baseline = synthetic_fields()
            case_path, baseline_path = root / "case.npz", root / "baseline.npz"
            np.savez(case_path, **case)
            np.savez(baseline_path, **baseline)
            report = run_composition(MISSION, REFERENCE_NOX_KG_NO2_BASIS, case_path,
                                     baseline_path, None, root / "out")
            self.assertAlmostEqual(report["global_ozone_change_tg"], 0.003)
            self.assertEqual(report["status"], "Global ozone calculated, maps pending")
            self.assertFalse((root / "out").exists())
            baseline["cs_area"][0, 0, 0] *= 2
            np.savez(baseline_path, **baseline)
            report = run_composition(MISSION, REFERENCE_NOX_KG_NO2_BASIS, case_path,
                                     baseline_path, None, root / "out")
            self.assertNotIn("global_ozone_change_tg", report)
            self.assertIn("face order", report["issues"][-1])

    def test_main_writes_set_2_outputs_from_valid_files(self):
        source = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/Emissions").mkdir(parents=True)
            gc_output = root / "data/GC_Output"
            gc_output.mkdir()
            case, baseline = synthetic_fields()
            case_path, baseline_path = gc_output / "synthetic_case.npz", gc_output / "synthetic_base.npz"
            np.savez(case_path, **case)
            np.savez(baseline_path, **baseline)
            with h5py.File(gc_output / "c48_grid.nc4", "w") as data:
                data["lat"], data["lon"] = synthetic_grid_centres()
                data["area"] = case["cs_area"]
            np.testing.assert_array_equal(read_c48_grid(gc_output / "c48_grid.nc4")["cs_area"], case["cs_area"])
            subprocess.run(
                [sys.executable, str(source / "main.py"), "data", "--emissions-config",
                 str(source / "legacy_cruise_assumptions.json"), "--composition",
                 str(case_path), str(baseline_path)],
                cwd=root, env={**os.environ, "MPLBACKEND": "Agg"}, check=True,
                capture_output=True, text=True,
            )
            results = root / "Working_Results"
            mission = json.loads((results / "mission_summary.json").read_text(encoding="utf-8"))["missions"][0]
            annual_nox = mission["cruise_emissions"]["annual"]["nox_kg_no2_basis"]
            scale = annual_nox / REFERENCE_NOX_KG_NO2_BASIS
            output = results / "Composition"
            composition = json.loads((output / "composition.json").read_text(encoding="utf-8"))
            self.assertEqual(composition, mission["composition"])
            self.assertAlmostEqual(composition["global_ozone_change_tg"], 0.003 * scale)
            with np.load(output / "surface_changes.npz", allow_pickle=False) as surface:
                np.testing.assert_allclose(surface["ozone_change_pptv"][0, 0, :2],
                                           np.array([800, -200]) * scale)
                np.testing.assert_allclose(surface["pm25_change_ng_m3"][0, 0, :2],
                                           np.array([20, -10]) * scale)
            for name in ("Ozone.png", "PM.png"):
                self.assertEqual((output / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
