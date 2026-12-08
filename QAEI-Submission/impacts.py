"""Tutorial 4 basic health, climate and valuation calculations."""

import math
from pathlib import Path

import h5py
import numpy as np

from composition import C48_SHAPE


# Tutorial 4, slides 6–7, 10, 13 and 14. Monetary outputs use 2024 US dollars.
AGE_30_PLUS_FRACTION = 0.65
PM_BASELINE_RATE = 0.007
OZONE_BASELINE_RATE = 490 / 1_000_000
PM_BETA_PER_UG_M3 = math.log1p(0.01)
OZONE_BETA_PER_PPBV = math.log1p(0.14) / 10
US_VSL_2006 = 7_400_000
TUTORIAL_INCOME_RATIO = 1.86
TUTORIAL_DEFLATOR_RATIO = 1.49
INCOME_ELASTICITY = 0.7
def calc_us_vsl(year, *, income_ratio=None, deflator_ratio=None):
    """T4 slides 10 and 13. Ratios are relative to the US 2006 base year."""
    if income_ratio is None and deflator_ratio is None:
        if year == 2006:
            return US_VSL_2006
        if year == 2024:
            income_ratio, deflator_ratio = TUTORIAL_INCOME_RATIO, TUTORIAL_DEFLATOR_RATIO
    if any(v is None or not math.isfinite(v) or v <= 0 for v in (income_ratio, deflator_ratio)):
        raise ValueError("Supply positive income and deflator ratios for the requested year.")
    return US_VSL_2006 * income_ratio ** INCOME_ELASTICITY * deflator_ratio


VSL_USD_2024 = calc_us_vsl(2024)
SCC_USD_2024_PER_TONNE = 226.0

# Tutorial 2, slide 24. The factor already uses NOx mass expressed as NO2.
NOX_GWP100_PER_KG_NO2 = 34.7

# v3 brief p. 3. EASA's 2024 conventional fuel benchmark and the ECB's 2024 FX rate.
SAF_NOX_FRACTION = 0.95
SAF_NUMBER_FRACTION = 0.50
SAF_PRICE_MULTIPLE = 2.0
CONVENTIONAL_FUEL_EUR_PER_TONNE = 734.0
USD_PER_EUR_2024 = 1.0824
FUEL_USD_2024_PER_KG = CONVENTIONAL_FUEL_EUR_PER_TONNE * USD_PER_EUR_2024 / 1000


def read_population(path, area_m2):
    """Read counts in Set 2 face order and cross-check density against cell areas."""
    path = Path(path)
    if np.shape(area_m2) != C48_SHAPE or not np.isfinite(area_m2).all() or np.any(area_m2 <= 0):
        raise ValueError("Expected positive, finite C48 cell areas from the composition run.")
    with h5py.File(path, "r") as data:
        counts = _population_field(data, "pop")
        if "pop_per_m2" in data:
            density = _population_field(data, "pop_per_m2")
            if not np.allclose(counts, density * area_m2, rtol=1e-6, atol=1e-8):
                raise ValueError("Population counts and density disagree with the Set 2 cell areas.")
    if counts.sum() <= 0:
        raise ValueError("The population grid must contain people.")
    return counts


def _population_field(data, name):
    if name not in data:
        raise ValueError(f"Population file is missing {name}.")
    values = np.asarray(data[name], dtype=np.float64)
    if values.shape == (1, *C48_SHAPE):
        values = values[0]
    if values.shape != C48_SHAPE or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{name} must contain one finite, non-negative C48 field.")
    return values


def calc_exposure(change, counts):
    """Tutorial 2, slide 22. Weight each signed cell change by people living there."""
    change = np.asarray(change, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    if change.shape != counts.shape or not np.isfinite(change).all():
        raise ValueError("Concentration changes must be finite and match the population grid.")
    if not np.isfinite(counts).all() or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("Population counts must be finite, non-negative and have a positive sum.")
    return float(np.average(change, weights=counts))


population_weighted_mean = calc_exposure


def pm25_to_morts(delta_pm_ug_m3, people_30_plus):
    """Expected annual change in all-cause deaths for the PM2.5 endpoint."""
    return people_30_plus * PM_BASELINE_RATE * math.expm1(PM_BETA_PER_UG_M3 * delta_pm_ug_m3)


def o3_to_morts(delta_ozone_ppbv, people_30_plus):
    """Expected annual change in respiratory deaths for the ozone endpoint."""
    return people_30_plus * OZONE_BASELINE_RATE * math.expm1(OZONE_BETA_PER_PPBV * delta_ozone_ppbv)


def evaluate_impacts(annual, global_ozone_tg, ozone_ppbv, pm_ug_m3, people_30_plus,
                     contrail_tco2e, annual_seat_km):
    """Convert one scenario's signed exposure and annual inventory to the five endpoints."""
    deaths = {"ozone": o3_to_morts(ozone_ppbv, people_30_plus),
              "pm25": pm25_to_morts(pm_ug_m3, people_30_plus)}
    climate = {"co2": annual["co2_kg"] / 1000,
               "nox": annual["nox_kg_no2_basis"] * NOX_GWP100_PER_KG_NO2 / 1000,
               "contrails": contrail_tco2e}
    return {
        "annual_cruise_inventory": annual,
        "global_ozone_change_tg": global_ozone_tg,
        "population_weighted_ozone_change_ppbv": ozone_ppbv,
        "population_weighted_pm25_change_ug_m3": pm_ug_m3,
        **value_impacts(deaths, climate, annual_seat_km, VSL_USD_2024, SCC_USD_2024_PER_TONNE),
    }


def value_impacts(deaths, climate, annual_seat_km, vsl, scc):
    """Value the two health endpoints and the signed climate terms in 2024 USD."""
    climate_cost = {name: tonnes * scc for name, tonnes in climate.items()}
    health_cost = {name: value * vsl for name, value in deaths.items()}
    climate_subtotal = math.fsum(climate_cost.values())
    health_subtotal = math.fsum(health_cost.values())
    total_cost = climate_subtotal + health_subtotal
    return {
        "attributable_deaths_per_year": deaths,
        "annual_gwp100_tco2e": climate,
        "total_annual_gwp100_tco2e": math.fsum(climate.values()),
        "annual_climate_cost_usd_2024": climate_cost,
        "annual_health_cost_usd_2024": health_cost,
        "total_climate_cost_usd_2024": climate_subtotal,
        "total_health_cost_usd_2024": health_subtotal,
        "total_environmental_cost_usd_2024": total_cost,
        "environmental_cost_usd_2024_per_available_seat_km": total_cost / annual_seat_km,
        "climate_share_of_environmental_cost_percent": 100 * climate_subtotal / total_cost if total_cost else None,
    }


def fuel_comparison(bau, saf):
    """Compare annual damage and fuel spend at the coursework fuel prices."""
    avoided = bau["total_environmental_cost_usd_2024"] - saf["total_environmental_cost_usd_2024"]
    fuel_kg = bau["annual_cruise_inventory"]["fuel_burn_kg"]
    bau_spend = fuel_kg * FUEL_USD_2024_PER_KG
    saf_spend = saf["annual_cruise_inventory"]["fuel_burn_kg"] * FUEL_USD_2024_PER_KG * SAF_PRICE_MULTIPLE
    premium = saf_spend - bau_spend
    return {
        "avoided_environmental_damage_usd_2024": avoided,
        "bau_fuel_spend_usd_2024": bau_spend, "saf_fuel_spend_usd_2024": saf_spend,
        "incremental_fuel_spend_usd_2024": premium,
        "net_benefit_after_premium_usd_2024": avoided - premium,
        "break_even_premium_usd_2024_per_kg": avoided / fuel_kg if fuel_kg > 0 else None,
    }


def compare_fuels(mission, annual, global_ozone_tg, contrails, ozone_change_pptv,
                  pm25_change_ng_m3, counts):
    """Apply the slide method to BAU and the v3 SAF scenario on matched operations."""
    # Convert Set 2 map units to the health coefficients' units once.
    ozone_ppbv = calc_exposure(ozone_change_pptv, counts) / 1000
    pm_ug_m3 = calc_exposure(pm25_change_ng_m3, counts) / 1000
    population = float(np.sum(counts, dtype=np.float64))
    adults = population * AGE_30_PLUS_FRACTION
    contrail_tco2e = contrails["annual_contrail_gwp100_tco2e"]
    # Available seat-km use all installed seats, regardless of occupancy.
    seat_km = mission["annual_distance_km"] * mission["seats_given"]
    bau = evaluate_impacts(annual, global_ozone_tg, ozone_ppbv, pm_ug_m3, adults, contrail_tco2e, seat_km)

    # The supplied composition model is linear in NOx. Apply the 5% cut once
    # upstream of the nonlinear mortality functions. Particle size is unspecified.
    saf_inventory = {
        **annual, "nox_kg_no2_basis": annual["nox_kg_no2_basis"] * SAF_NOX_FRACTION,
        "nvpm_number_particles": annual["nvpm_number_particles"] * SAF_NUMBER_FRACTION,
        "so2_kg": 0.0, "sulphate_kg": 0.0, "nvpm_mass_kg": None,
    }
    saf = evaluate_impacts(saf_inventory, global_ozone_tg * SAF_NOX_FRACTION,
                           ozone_ppbv * SAF_NOX_FRACTION, pm_ug_m3 * SAF_NOX_FRACTION,
                           adults, contrail_tco2e, seat_km)
    return {
        "route": mission["route"], "aircraft": mission["aircraft"],
        "annual_one_way_flights": mission["annual_one_way_flights"],
        "annual_available_seat_km": seat_km,
        "contrail_reference_year": contrails["reference_year"],
        "flight_percentages": contrails["flight_percentages"],
        "population_2015": population, "population_30_plus_estimate": adults,
        "parameters": {
            "age_30_plus_fraction": AGE_30_PLUS_FRACTION,
            "pm_all_cause_baseline_deaths_per_person_year": PM_BASELINE_RATE,
            "pm_beta_per_ug_m3": PM_BETA_PER_UG_M3,
            "ozone_respiratory_baseline_deaths_per_person_year": OZONE_BASELINE_RATE,
            "ozone_beta_per_ppbv": OZONE_BETA_PER_PPBV,
            "nox_gwp100_kg_co2e_per_kg_no2": NOX_GWP100_PER_KG_NO2,
            "vsl_usd_2006": US_VSL_2006, "tutorial_income_ratio": TUTORIAL_INCOME_RATIO,
            "tutorial_deflator_ratio": TUTORIAL_DEFLATOR_RATIO, "income_elasticity": INCOME_ELASTICITY,
            "vsl_usd_2024": VSL_USD_2024, "scc_usd_2024_per_tco2e": SCC_USD_2024_PER_TONNE,
            "saf_nox_fraction": SAF_NOX_FRACTION, "saf_particle_number_fraction": SAF_NUMBER_FRACTION,
            "saf_price_multiple": SAF_PRICE_MULTIPLE,
            "conventional_fuel_eur_2024_per_tonne": CONVENTIONAL_FUEL_EUR_PER_TONNE,
            "usd_per_eur_2024": USD_PER_EUR_2024, "conventional_fuel_usd_2024_per_kg": FUEL_USD_2024_PER_KG,
        },
        "assumptions": [
            "Annual mean surface ozone is a proxy for annual mean daily maximum 8-hour ozone (MDA8).",
            "A uniform 65% age-30+ share applies to the 2015 gridded population.",
            "Both health endpoints use one US-reference VSL from the Tutorial 4 slide 13 example.",
            "The basic comparison holds fuel burn, combustion CO2 and contrail forcing fixed for SAF.",
            "The composition archives resolve the NOx perturbation. Direct soot and sulphate exposure and lifecycle CO2 are outside this estimate.",
            "The particle-number reduction alone leaves SAF nvPM mass undetermined.",
            "The conventional fuel price uses a European 2024 reference as a proxy for the route's purchase price.",
        ],
        "bau": bau, "saf": saf,
        "fuel_comparison": fuel_comparison(bau, saf),
    }
