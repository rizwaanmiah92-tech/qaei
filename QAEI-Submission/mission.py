"""First assessed-model stage: route geometry and conditional cruise time.

Given values live in scenario_data.json. Working assumptions are passed
separately, so a source data card is never mistaken for an operating condition.
"""

import json
import math
from pathlib import Path

from practice_flight import cruise_speed_m_s, great_circle_distance_m


def dms_to_degrees(degrees, minutes, seconds, hemisphere):
    """Convert non-negative degrees/minutes/seconds to signed decimal degrees."""
    if hemisphere not in {"N", "S", "E", "W"}:
        raise ValueError("Hemisphere must be N, S, E or W.")
    if not all(math.isfinite(x) for x in (degrees, minutes, seconds)):
        raise ValueError("DMS values must be finite.")
    limit = 90 if hemisphere in {"N", "S"} else 180
    if degrees < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError("Use non-negative degrees and minutes/seconds below 60.")
    decimal = degrees + minutes / 60 + seconds / 3600
    if decimal > limit:
        raise ValueError("Coordinate exceeds its latitude/longitude limit.")
    return -decimal if hemisphere in {"S", "W"} else decimal


def load_data():
    """Read the documented data cards, independent of the current directory."""
    path = Path(__file__).with_name("scenario_data.json")
    return json.loads(path.read_text(encoding="utf-8"))


def airport_coordinates(airport):
    """Return a (latitude, longitude) pair in decimal degrees."""
    return (dms_to_degrees(*airport["latitude_dms"]),
            dms_to_degrees(*airport["longitude_dms"]))


def cruise_mission(origin, destination, mach, temperature_k):
    """Return distance and flight time for a direct, constant-Mach flight.

    The clean slide gives the first three inputs. Temperature is an explicit
    fourth input here because Mach alone cannot determine true airspeed.
    No wind, climb, descent, taxi or route detour is represented.
    """
    distance_m = great_circle_distance_m(*origin, *destination)
    speed_m_s = cruise_speed_m_s(mach, temperature_k)
    return {"distance_m": distance_m, "true_airspeed_m_s": speed_m_s,
            "flight_time_s": distance_m / speed_m_s}


def scenario_mission(data, scenario_key, temperature_k=None, days_per_year=365):
    """Calculate known geometry first; time is added only with a temperature."""
    if isinstance(days_per_year, bool) or not isinstance(days_per_year, int) or days_per_year <= 0:
        raise ValueError("Operating days must be a positive integer.")
    scenario = data["scenarios"][scenario_key]
    origin = airport_coordinates(data["airports"][scenario["origin"]])
    destination = airport_coordinates(data["airports"][scenario["destination"]])
    distance_m = great_circle_distance_m(*origin, *destination)
    # One daily round trip provides two one-way cruise legs on each operating day.
    annual_flights = 2 * days_per_year
    result = {
        "scenario": scenario_key,
        "route": f"{scenario['origin']}-{scenario['destination']}",
        "aircraft": scenario["aircraft"]["name"],
        "dataset_code_per_v3": scenario["dataset_code_v3"],
        "file_mapping_status": "Route code from the v3 brief. Dataset checks run separately.",
        "origin_lat_lon_deg": list(origin),
        "destination_lat_lon_deg": list(destination),
        "cruise_mach_given": scenario["aircraft"]["cruise_mach"],
        "one_way_distance_km": distance_m / 1000,
        "annual_one_way_flights": annual_flights,
        "annual_distance_km": annual_flights * distance_m / 1000,
        "seats_given": scenario["aircraft"]["seats"],
        "load_factor_given": scenario["load_factor"],
        "mean_passengers_per_flight": scenario["aircraft"]["seats"] * scenario["load_factor"],
        "assumptions": [
            "Spherical Earth radius 6371 km; direct great-circle flight.",
            f"One round trip per day over {days_per_year} operating days.",
            "Return distance equals outbound distance by geometric symmetry.",
            "Fractional passenger count is a mean from the specified load factor.",
        ],
    }
    if temperature_k is None:
        result["cruise_time_status"] = "Not calculated: specify cruise air temperature"
    else:
        flight = cruise_mission(origin, destination,
                                scenario["aircraft"]["cruise_mach"], temperature_k)
        result.update(
            cruise_temperature_k_assumed=temperature_k,
            true_airspeed_m_s=flight["true_airspeed_m_s"],
            one_way_cruise_time_h=flight["flight_time_s"] / 3600,
            annual_cruise_time_h=annual_flights * flight["flight_time_s"] / 3600,
            cruise_time_status="Conditional on the supplied temperature; no wind or phase times",
        )
        result["assumptions"].extend([
            "Constant cruise air temperature from the run inputs.",
            "Constant given Mach, still air, cruise-only time on both legs.",
        ])
    return result
