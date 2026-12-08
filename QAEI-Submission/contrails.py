"""Basic Set 3 from the course's pre-calculated daily contrail simulations."""

import calendar
import csv
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np


# QAEI Tutorial 3, slide 21, and Tutorial 4, slide 4.
EARTH_SURFACE_AREA_M2 = 5.1e14
CONTRAIL_ERF_RF_RATIO = 0.42
CO2_AGWP100_W_YR_M2_PER_KG = 8.8e-14
SECONDS_PER_YEAR = 365 * 24 * 3600


def p_sat_liquid(temperature_k):
    """Tutorial 3 slide 5, WMO liquid saturation vapour pressure in Pa."""
    return 611.2 * np.exp((17.62 * temperature_k - 4812.9) / (temperature_k - 30.03))


def p_sat_ice(temperature_k):
    """Tutorial 3 slide 5, WMO ice saturation vapour pressure in Pa."""
    return 611.2 * np.exp((22.46 * temperature_k - 6134.9) / (temperature_k - 0.53))


def mixing_line(pressure_pa, efficiency, *, water_ei, heating_value_j_kg):
    """Tutorial 3 slide 6. Exhaust mixing-line gradient G in Pa/K."""
    if not (pressure_pa > 0 and 0 <= efficiency < 1 and water_ei > 0 and heating_value_j_kg > 0):
        raise ValueError("Check pressure, efficiency, water EI and fuel heating value.")
    return water_ei * 1004 * pressure_pa / (0.622 * heating_value_j_kg * (1 - efficiency))


def estimate_critical_temperature(gradient, water_pressure_pa):
    """Find the liquid saturation tangent numerically and return formation threshold in K."""
    def slope(t):
        return p_sat_liquid(t) * (4812.9 - 17.62 * 30.03) / (t - 30.03) ** 2

    low, high = 180.0, 273.15
    if not (slope(low) <= gradient <= slope(high) and np.isfinite(water_pressure_pa) and water_pressure_pa >= 0):
        raise ValueError("Expected a liquid tangent in the cruise temperature range and valid vapour pressure.")
    for _ in range(60):
        mid = (low + high) / 2
        if slope(mid) < gradient:
            low = mid
        else:
            high = mid
    tangent_k = (low + high) / 2
    return tangent_k - (p_sat_liquid(tangent_k) - water_pressure_pa) / gradient


def _read_month(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            time, forcing, distance, waypoints = (
                data[name] for name in ("time", "ef", "distance_in_km", "waypoints")
            )
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError(f"Cannot read {path} as a course contrail archive: {error}") from error

    if (time.ndim != 1 or time.size == 0 or time.dtype.kind != "M"
            or np.isnat(time).any()):
        raise ValueError(f"{path.name} must contain one nonempty vector of valid timestamps.")
    if (forcing.shape != time.shape or forcing.dtype.kind not in "fiu"
            or not np.isfinite(forcing).all()):
        raise ValueError(f"{path.name} must give one finite energy forcing value per timestamp.")
    if (distance.ndim != 0 or distance.dtype.kind not in "fiu"
            or not np.isfinite(distance) or distance <= 0):
        raise ValueError(f"{path.name} must give a positive scalar distance in km.")
    if (waypoints.ndim != 2 or waypoints.shape[1] != 2 or waypoints.shape[0] < 2
            or waypoints.dtype.kind not in "fiu" or not np.isfinite(waypoints).all()
            or np.any(np.abs(waypoints[:, 1]) > 90)):
        raise ValueError(f"{path.name} must give finite waypoints in (longitude, latitude) order.")
    return time, forcing, float(distance), waypoints


def _summarize_month(month, forcing, distance_km):
    energy_j = fsum(forcing)
    count = int(forcing.size)
    warming = int(np.count_nonzero(forcing > 0))
    cooling = int(np.count_nonzero(forcing < 0))
    return {
        "month": month,
        "sampled_legs": count,
        "warming_legs": warming,
        "cooling_legs": cooling,
        "zero_legs": count - warming - cooling,
        "net_sampled_energy_forcing_j": energy_j,
        "mean_energy_forcing_j_per_flight_km": energy_j / count / distance_km,
    }


def summarize_contrails(mission, data_dir):
    """Validate a full reference year and scale each leg equally to annual operations."""
    data_dir = Path(data_dir)
    dataset_code = mission["dataset_code_per_v3"]
    annual_legs = mission["annual_one_way_flights"]
    if isinstance(annual_legs, bool) or not isinstance(annual_legs, int) or annual_legs <= 0:
        raise ValueError("Contrail annualisation requires a positive integer number of legs.")

    monthly = []
    for month in range(1, 13):
        path = data_dir / f"{dataset_code}_{month:02d}.npz"
        time, forcing, distance_km, waypoints = _read_month(path)
        if month == 1:
            year = time[0].astype("datetime64[Y]")
            reference_distance_km, reference_waypoints = distance_km, waypoints
            first_departure = np.datetime_as_string(time[0], unit="s")
        if (not np.isclose(distance_km, reference_distance_km, rtol=0, atol=1e-6)
                or not np.array_equal(waypoints, reference_waypoints)):
            raise ValueError(f"{path.name} does not use the same trajectory as January.")
        start = year.astype("datetime64[M]") + np.timedelta64(month - 1, "M")
        next_month = start + np.timedelta64(1, "M")
        expected_dates = np.arange(start, next_month, dtype="datetime64[D]")
        if not np.array_equal(time.astype("datetime64[D]"), expected_dates):
            raise ValueError(f"{path.name} must have one departure per calendar day of {start}.")
        monthly.append(_summarize_month(month, forcing, reference_distance_km))

    sampled_legs = sum(row["sampled_legs"] for row in monthly)
    sampled_counts = {
        sign: sum(row[f"{sign}_legs"] for row in monthly)
        for sign in ("warming", "cooling", "zero")
    }
    mean_ef_j = fsum(row["net_sampled_energy_forcing_j"] for row in monthly) / sampled_legs
    # The archive samples the outbound leg. The return leg uses the same mean forcing.
    annual_ef_j = mean_ef_j * annual_legs
    mean_rf = annual_ef_j / (EARTH_SURFACE_AREA_M2 * SECONDS_PER_YEAR)
    return {
        "status": "Complete",
        "route": mission["route"],
        "dataset_code_per_v3": dataset_code,
        "reference_year": int(str(year)),
        "first_simulated_departure_utc": first_departure + "Z",
        "simulated_distance_km": reference_distance_km,
        "first_waypoint_lon_lat": reference_waypoints[0].tolist(),
        "last_waypoint_lon_lat": reference_waypoints[-1].tolist(),
        "sampled_legs": sampled_legs,
        "annual_one_way_flights": annual_legs,
        "sampled_flight_counts": sampled_counts,
        "expected_annual_flight_counts": {
            sign: count * annual_legs / sampled_legs for sign, count in sampled_counts.items()
        },
        "flight_percentages": {
            sign: 100 * count / sampled_legs for sign, count in sampled_counts.items()
        },
        "mean_energy_forcing_j_per_leg": mean_ef_j,
        "mean_energy_forcing_j_per_flight_km": mean_ef_j / reference_distance_km,
        "annual_energy_forcing_j": annual_ef_j,
        "annual_global_mean_rf_w_m2": mean_rf,
        "annual_contrail_gwp100_tco2e": mean_rf * CONTRAIL_ERF_RF_RATIO / CO2_AGWP100_W_YR_M2_PER_KG / 1000,
        "gwp100_conversion": {
            "erf_to_rf_ratio": CONTRAIL_ERF_RF_RATIO,
            "co2_agwp100_w_year_m2_per_kg": CO2_AGWP100_W_YR_M2_PER_KG,
            "earth_surface_area_m2": EARTH_SURFACE_AREA_M2,
            "seconds_per_year": SECONDS_PER_YEAR,
        },
        "annualisation_assumption": "The return leg has the same contrail forcing as the outbound leg.",
        "monthly": monthly,
    }


def run_contrails(mission, data_dir, output_dir):
    """Write the checked summary and monthly outputs for Set 3."""
    report = summarize_contrails(mission, data_dir)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        files = Path(temporary)
        summary = files / "contrails.json"
        summary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        monthly = files / "contrails_monthly.csv"
        with monthly.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=report["monthly"][0].keys())
            writer.writeheader()
            writer.writerows(report["monthly"])
        chart = files / "Contrails.png"
        _plot_monthly_forcing(chart, report)
        for path in (summary, monthly, chart):
            path.replace(directory / path.name)
    return report


def _plot_monthly_forcing(path, report):
    import matplotlib.pyplot as plt

    months = [calendar.month_abbr[row["month"]] for row in report["monthly"]]
    means = [row["mean_energy_forcing_j_per_flight_km"] / 1e9 for row in report["monthly"]]
    annual_mean = report["mean_energy_forcing_j_per_flight_km"] / 1e9
    colors = ["#b64f32" if mean > 0 else "#28799b" for mean in means]
    route = report["route"].replace("-", "–")

    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    try:
        ax.bar(months, means, color=colors, width=0.64, zorder=3)
        ax.axhline(0, color="#637181", linewidth=0.9, zorder=2)
        ax.axhline(annual_mean, color="#1d2937", linestyle="--", linewidth=1.2,
                   label=f"Annual mean {annual_mean:+.2f} GJ/km per flight", zorder=4)
        ax.set_title(f"{route} monthly contrail forcing · {report['reference_year']}",
                     loc="left", weight="semibold", pad=13)
        ax.set_ylabel("Mean net energy forcing (GJ/km per flight)")
        ax.grid(axis="y", color="#d9e1ea", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper right", frameon=False)
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def prep_pycontrails_input(mission, inventory, aircraft, departure_utc, n=64):
    """Prepare Tutorial 3 slide 16 cruise-waypoint data for one outbound flight."""
    from datetime import timedelta, timezone
    from fuel_grid import calc_waypoints

    if departure_utc.utcoffset() is None:
        raise ValueError("Supply a timezone-aware departure time.")
    departure = departure_utc.astimezone(timezone.utc)
    lat, lon = calc_waypoints(mission["origin_lat_lon_deg"], mission["destination_lat_lon_deg"], n).T
    seconds = np.linspace(0, mission["one_way_cruise_time_h"] * 3600, n)
    flow = inventory["whole_aircraft_mean_fuel_flow_kg_s"]
    return {
        "latitude": lat, "longitude": lon,
        "time": [departure + timedelta(seconds=float(s)) for s in seconds],
        "altitude": np.full(n, inventory["assumptions"]["cruise_altitude_m"]),
        "mach_number": np.full(n, mission["cruise_mach_given"]),
        "true_airspeed": np.full(n, mission["true_airspeed_m_s"]),
        "aircraft_mass": inventory["cruise_start_mass_kg"] - flow * seconds,
        "fuel_flow": np.full(n, flow),
        "nvpm_ei_n": np.full(n, inventory["nvpm_number_ei_particles_kg_fuel"]),
    }, {"aircraft_type": aircraft["name"], "wingspan": aircraft["wingspan_m"]}
