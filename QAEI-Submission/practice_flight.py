"""Learning example: the supplied A320 Berlin–Manchester problem sheet.

This is a validation exercise, not an assessed airline scenario. Only the
Python standard library is required. All calculations use SI units internally.
"""

import argparse
import json
import math
from pathlib import Path


def great_circle_distance_m(lat0_deg, lon0_deg, lat1_deg, lon1_deg,
                            earth_radius_m=6_371_000.0):
    """Shortest distance on a spherical Earth; input angles are in degrees."""
    if not all(math.isfinite(x) for x in
               (lat0_deg, lon0_deg, lat1_deg, lon1_deg, earth_radius_m)):
        raise ValueError("Coordinates and Earth radius must be finite.")
    if not (-90 <= lat0_deg <= 90 and -90 <= lat1_deg <= 90):
        raise ValueError("Latitude must be between -90 and 90 degrees.")
    if earth_radius_m <= 0:
        raise ValueError("Earth radius must be positive.")
    # West and south are negative. Python trigonometric functions use radians.
    phi0, lam0, phi1, lam1 = map(
        math.radians, (lat0_deg, lon0_deg, lat1_deg, lon1_deg)
    )
    haversine = (math.sin((phi1 - phi0) / 2) ** 2
                 + math.cos(phi0) * math.cos(phi1)
                 * math.sin((lam1 - lam0) / 2) ** 2)
    # Round-off can otherwise make the square root invalid near antipodes.
    haversine = min(1.0, max(0.0, haversine))
    central_angle = 2 * math.atan2(math.sqrt(haversine),
                                 math.sqrt(1 - haversine))
    return earth_radius_m * central_angle


def cruise_speed_m_s(mach, temperature_k):
    """True airspeed V = Mach * sqrt(gamma * R_air * T)."""
    if not all(math.isfinite(x) and x > 0 for x in (mach, temperature_k)):
        raise ValueError("Mach number and temperature must be positive and finite.")
    gamma = 1.4
    # 8.314 is the MOLAR gas constant, J/(mol K), despite the sheet's unit typo.
    molar_gas_constant = 8.314
    molar_mass_air_kg_mol = 28.97 / 1000
    specific_gas_constant = molar_gas_constant / molar_mass_air_kg_mol
    return mach * math.sqrt(gamma * specific_gas_constant * temperature_k)


def fuel_budget(distance_m, dry_mass_kg, takeoff_burn_kg, descent_burn_kg,
                reserve_fraction, lift_to_drag, efficiency, lhv_j_kg):
    """Solve cruise burn with reserve defined as a fraction of INITIAL fuel.

    dry_mass = operating empty mass + payload (no fuel).
    All fuel quantities and the returned fuel flow concern the WHOLE aircraft.
    """
    values = (distance_m, dry_mass_kg, takeoff_burn_kg, descent_burn_kg,
              reserve_fraction, lift_to_drag, efficiency, lhv_j_kg)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("All fuel-budget inputs must be finite.")
    if min(distance_m, takeoff_burn_kg, descent_burn_kg) < 0 or dry_mass_kg <= 0:
        raise ValueError("Distance/burns must be non-negative; dry mass positive.")
    if not 0 <= reserve_fraction < 1 or not 0 < efficiency <= 1:
        raise ValueError("Reserve fraction must be in [0, 1); efficiency in (0, 1].")
    if lift_to_drag <= 0 or lhv_j_kg <= 0:
        raise ValueError("L/D and heating value must be positive.")

    g_m_s2 = 9.81
    exponent = g_m_s2 * distance_m / (lhv_j_kg * lift_to_drag * efficiency)
    a = math.expm1(exponent)  # exp(exponent) - 1, accurate for small arguments.
    # Loaded fuel = burned fuel / (1 - reserve_fraction).
    reserve_to_burn_ratio = reserve_fraction / (1 - reserve_fraction)
    denominator = 1 - a * reserve_to_burn_ratio
    if denominator <= 0:
        raise ValueError("No finite positive fuel budget exists for these inputs.")
    cruise_burn = a * (
        dry_mass_kg + descent_burn_kg
        + reserve_to_burn_ratio * (takeoff_burn_kg + descent_burn_kg)
    ) / denominator
    total_burn = takeoff_burn_kg + cruise_burn + descent_burn_kg
    loaded = total_burn / (1 - reserve_fraction)
    reserve = reserve_fraction * loaded
    cruise_end_mass = dry_mass_kg + descent_burn_kg + reserve
    return {
        "cruise_fuel_burn_kg": cruise_burn,
        "total_fuel_burn_kg": total_burn,
        "initial_fuel_loaded_kg": loaded,
        "landing_reserve_kg": reserve,
        "cruise_start_mass_kg": cruise_end_mass + cruise_burn,
        "cruise_end_mass_kg": cruise_end_mass,
    }


def example_results():
    """Inputs from Problem Set 1 and ISA table, not from airline datasheets."""
    distance = great_circle_distance_m(52.37, 13.50, 53.35, -2.28)
    speed = cruise_speed_m_s(mach=0.84, temperature_k=219.9)
    duration = distance / speed  # Still air; take-off/landing time neglected.
    fuel = fuel_budget(
        distance_m=distance, dry_mass_kg=(42.6 + 15.0) * 1000,
        takeoff_burn_kg=1000, descent_burn_kg=500,
        reserve_fraction=0.10, lift_to_drag=18,
        efficiency=0.30, lhv_j_kg=44e6,
    )
    burned = fuel["total_fuel_burn_kg"]
    # These factors are whole-aircraft emissions per kg of fuel actually burned.
    sulphur_mass = burned * 600e-6
    emissions = {
        "CO2_kg": 3.16 * burned,
        "H2O_kg": 1.25 * burned,
        "SO2_kg": sulphur_mass * 0.98 * (64 / 32),
        "H2SO4_kg": sulphur_mass * 0.02 * (98 / 32),
    }
    # Part (d) deliberately starts at 9 km, unlike the 10.5 km ISA state in (a).
    start_pressure_pa = 30_742.1
    mass_ratio = fuel["cruise_end_mass_kg"] / fuel["cruise_start_mass_kg"]
    end_pressure_pa = start_pressure_pa * mass_ratio
    # The worksheet asks for an isothermal hydrostatic approximation.
    r_air = 8.314 / 0.02897
    climb_isothermal = r_air * 229.6 / 9.81 * math.log(1 / mass_ratio)
    # Independent approximate interpretation using the given 9–9.5 km ISA rows.
    climb_table = (start_pressure_pa - end_pressure_pa) / (30_742.1 - 28_523.2) * 500
    return {
        "status": "Practice example only; not coursework airline results",
        "distance_km": distance / 1000,
        "cruise_temperature_k": 219.9,
        "true_airspeed_m_s": speed,
        "flight_time_min": duration / 60,
        **fuel,
        "average_whole_aircraft_fuel_flow_kg_s": burned / duration,
        **emissions,
        "part_d_end_pressure_hpa": end_pressure_pa / 100,
        "part_d_isothermal_climb_m": climb_isothermal,
        "part_d_ISA_table_climb_m": climb_table,
        "assumptions": [
            "Spherical Earth, radius 6371 km; still air; direct great-circle route.",
            "Time uses the cruise-only approximation even though phase fuel is included.",
            "Landing reserve is 10% of initial loaded fuel and is not burned.",
            "Sulphur is 600 ppm by mass: 98% to SO2, 2% to H2SO4.",
            "Part (d) is isothermal at 229.6 K; ISA interpolation is a comparison.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON results path")
    args = parser.parse_args()
    text = json.dumps(example_results(), indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
