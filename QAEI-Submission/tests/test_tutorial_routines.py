import unittest

import numpy as np

from composition import calc_column
from contrails import estimate_critical_temperature, p_sat_liquid
from emissions import calc_LTO, cruise_fuel
from fuel_grid import calc_waypoints
from impacts import calc_us_vsl


class TutorialRoutineChecks(unittest.TestCase):
    def test_start_and_end_mass_forms_agree(self):
        burn = cruise_fuel(20, 5e6, 85000, 43e6, 0.3)
        self.assertAlmostEqual(burn, cruise_fuel(20, 5e6, 85000 - burn, 43e6, 0.3, mass_at="end"))

    def test_lto_mode_order_engine_count_and_ei_units(self):
        fuel, emissions = calc_LTO([10, 0, 0, 0], [1, 0, 0, 1], engines=2)
        self.assertAlmostEqual(fuel, 2 * 60 * (0.7 + 26))
        self.assertAlmostEqual(emissions, 2 * 60 * 0.7 * 10)

    def test_waypoint_endpoints_and_column_units(self):
        np.testing.assert_allclose(calc_waypoints((0, 0), (0, 90), 3), [[0, 0], [0, 45], [0, 90]])
        # One mole spread over one square metre.
        np.testing.assert_allclose(calc_column([[0.048]], [1]), [6.02214076e19])

    def test_formation_threshold_has_correct_tangent(self):
        t = 235.0
        gradient = (p_sat_liquid(t + 0.001) - p_sat_liquid(t - 0.001)) / 0.002
        expected = t - (p_sat_liquid(t) - 5) / gradient
        self.assertAlmostEqual(estimate_critical_temperature(gradient, 5), expected, places=7)

    def test_vsl_years_and_external_ratios(self):
        self.assertEqual(calc_us_vsl(2006), 7.4e6)
        self.assertEqual(calc_us_vsl(2024), 7.4e6 * 1.86 ** .7 * 1.49)
        self.assertEqual(calc_us_vsl(2010, income_ratio=1, deflator_ratio=1.1), 7.4e6 * 1.1)
        with self.assertRaises(ValueError):
            calc_us_vsl(2010)

    def test_raw_ozone_columns_preserve_time_and_match_archive_units(self):
        from composition import ozone_column_du_from_vv

        vv = np.arange(1, 13).reshape(2, 3, 1, 2) * 1e-6
        air = np.full_like(vv, 28.97)
        area = np.array([[2., 5.]])
        result = ozone_column_du_from_vv(vv, air, area)
        for i in range(2):
            mass = vv[i] * 1000 * 0.048  # 28.97 kg of air contains 1000 mol
            archive_du = calc_column(mass, area) * 1e4 / 6.02214076e23 / 4.4615e-4
            np.testing.assert_allclose(result[i], archive_du)
        with self.assertRaises(ValueError):
            ozone_column_du_from_vv(vv, air[0], area)

    def test_slide_8_formation_and_supersaturation_are_distinct(self):
        from contrails import mixing_line, p_sat_ice

        for t, p, rhi, forms, supersaturated in (
            (220, 200, .99, True, False), (230, 300, 1.10, False, True),
            (240, 250, 1.05, False, True),
        ):
            gradient = mixing_line(p * 100, .30, water_ei=1.24, heating_value_j_kg=43.2e6)
            self.assertEqual(t <= estimate_critical_temperature(gradient, rhi * p_sat_ice(t)), forms)
            self.assertEqual(rhi > 1, supersaturated)

    def test_waypoint_mass_balance_and_utc(self):
        from datetime import datetime, timedelta, timezone
        from contrails import prep_pycontrails_input

        mission = dict(origin_lat_lon_deg=(0, 0), destination_lat_lon_deg=(0, 90),
                       one_way_cruise_time_h=1, cruise_mach_given=.78, true_airspeed_m_s=230)
        inventory = dict(assumptions={"cruise_altitude_m": 11000},
                         whole_aircraft_mean_fuel_flow_kg_s=.5, cruise_start_mass_kg=80000,
                         nvpm_number_ei_particles_kg_fuel=1e14)
        t = datetime(2019, 1, 1, 15, tzinfo=timezone(timedelta(hours=3)))
        aircraft = {"name": "Airbus A321neo", "wingspan_m": 35.8}
        points, info = prep_pycontrails_input(mission, inventory, aircraft, t, 3)
        np.testing.assert_allclose(points["aircraft_mass"], [80000, 79100, 78200])
        np.testing.assert_allclose(points["longitude"], [0, 45, 90])
        self.assertEqual(points["time"][-1].hour, 13)
        self.assertEqual(points["time"][0].utcoffset(), timedelta(0))
        self.assertEqual(info["wingspan"], 35.8)
