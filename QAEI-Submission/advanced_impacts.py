"""Advanced Set 4 for the paired BAU and SAF decision. See SET4_METHOD.md for sources."""

import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from basic_results import format_numerical_results
from fuel_grid import LATITUDE_EDGES
from impacts import (
    AGE_30_PLUS_FRACTION, OZONE_BASELINE_RATE, PM_BASELINE_RATE, SAF_NOX_FRACTION,
    SCC_USD_2024_PER_TONNE, VSL_USD_2024, calc_exposure, fuel_comparison,
    read_population, value_impacts,
)


# Relative risk and its 95% confidence limits per 10 ppbv or per 10 µg/m³.
OZONE_RISK = (1.12, 1.08, 1.16)  # Turner et al. (2016), respiratory mortality
PM_RISK = (1.06, 1.02, 1.11)     # Pope et al. (2002), all-cause mortality
# Net cruise NOx GWP100 in kg CO2e per kg N, south to north in 20-degree bands.
NOX_GWP100_PER_KG_N = (76, 47, 104, 572, 614, 189, 101, 86)  # Köhler et al. (2013)
SCC_2020_BY_RATE = {1.5: 340, 2.0: 190, 2.5: 120}  # EPA (2023), Table ES.1, 2020 emissions
CENTRAL_RATE = 2.0
# Weibull shape matching EPA Appendix B's 2006 mean $7.4m and SD $4.7m.
VSL_WEIBULL_SHAPE = 1.6131451375019368
VSL_WEIBULL_SCALE = VSL_USD_2024 / math.gamma(1 + 1 / VSL_WEIBULL_SHAPE)
DEFAULT_DRAWS = 20_000
DEFAULT_SEED = 42


def cruise_nox_factor(grid, annual_fuel_kg):
    """Weight the published response by fuel mass. Set 1 uses a uniform cruise NOx EI."""
    fuel = np.asarray(grid.annual_fuel_kg, dtype=float)
    if (fuel.shape != (180, 360) or not np.isfinite(fuel).all() or np.any(fuel < 0)
            or annual_fuel_kg <= 0 or not math.isclose(float(fuel.sum()), annual_fuel_kg, rel_tol=1e-10)):
        raise ValueError("Set 4 needs a 1-degree fuel grid matching the positive annual inventory.")
    fuel_by_lat = fuel.sum(axis=1)
    latitudes = LATITUDE_EDGES[:-1] + 0.5
    if np.any(fuel_by_lat[np.abs(latitudes) > 80] > 0):
        raise ValueError("The published cruise response covers latitudes from 80°S to 80°N.")
    bands = []
    for south, factor in zip(range(-80, 80, 20), NOX_GWP100_PER_KG_N):
        north = south + 20
        mass = float(fuel_by_lat[(latitudes >= south) & (latitudes < north)].sum())
        if mass > 0:
            bands.append({"south_deg": south, "north_deg": north, "fuel_fraction": mass / annual_fuel_kg,
                          "gwp100_per_kg_n": factor})
    per_kg_n = math.fsum(b["fuel_fraction"] * b["gwp100_per_kg_n"] for b in bands)
    return per_kg_n * 14 / 46, bands  # course inventory is kg NO2, only 14/46 of which is N


def risk_slopes(relative_risk, draws, rng):
    """Place the published point estimate first, followed by draws on the log-risk scale."""
    central, low, high = relative_risk
    beta = math.log(central) / 10
    standard_error = (math.log(high) - math.log(low)) / (2 * 1.96 * 10)
    return np.r_[beta, rng.normal(beta, standard_error, draws)]


def gridded_deaths(slopes, change, baseline_deaths):
    """Sum signed excess deaths over populated cells for each exposure-response slope."""
    change = np.asarray(change, dtype=float)
    baseline_deaths = np.asarray(baseline_deaths, dtype=float)
    if (change.shape != baseline_deaths.shape or not np.isfinite(change).all()
            or not np.isfinite(baseline_deaths).all() or np.any(baseline_deaths < 0)):
        raise ValueError("Concentration changes and baseline deaths must describe the same finite grid.")
    occupied = baseline_deaths > 0
    change, baseline_deaths = change[occupied], baseline_deaths[occupied]
    slopes = np.atleast_1d(slopes)
    deaths = np.empty(len(slopes))
    # Batching limits memory when thousands of coefficient draws share the same C48 grid.
    for start in range(0, len(slopes), 64):
        section = slice(start, start + 64)
        excess_risk = np.expm1(slopes[section, None] * change)
        deaths[section] = np.einsum("ij,j->i", excess_risk, baseline_deaths)
    return deaths


def percentiles(values):
    low, median, high = np.percentile(values, [2.5, 50, 97.5])
    return {"p2.5": float(low), "median": float(median), "p97.5": float(high)}


def evaluate_set4(basic, grid, ozone_ppbv, pm_ug_m3, counts, *, draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Compute central values and paired Monte Carlo comparisons at each discount rate."""
    if not isinstance(draws, int) or draws < 2:
        raise ValueError("Use at least two Monte Carlo draws.")
    if not math.isclose(float(np.sum(counts)), basic["population_2015"], rel_tol=1e-10):
        raise ValueError("The population must match the basic run.")
    for field, key in ((ozone_ppbv, "population_weighted_ozone_change_ppbv"),
                       (pm_ug_m3, "population_weighted_pm25_change_ug_m3")):
        if not math.isclose(calc_exposure(field, counts), basic["bau"][key], rel_tol=1e-10, abs_tol=1e-15):
            raise ValueError("The Set 2 exposure fields must match the basic run.")

    fuel_kg = basic["bau"]["annual_cruise_inventory"]["fuel_burn_kg"]
    nox_factor, bands = cruise_nox_factor(grid, fuel_kg)
    adults = np.asarray(counts) * AGE_30_PLUS_FRACTION
    # Draw once so each BAU–SAF pair uses the same health risks and value of a statistical life.
    rng = np.random.default_rng(seed)
    o3_slopes = risk_slopes(OZONE_RISK, draws, rng)
    pm_slopes = risk_slopes(PM_RISK, draws, rng)
    vsl = VSL_WEIBULL_SCALE * rng.weibull(VSL_WEIBULL_SHAPE, draws)
    report = dict(basic)
    report["parameters"] = {
        **basic["parameters"], "ozone_beta_per_ppbv": float(o3_slopes[0]),
        "pm_beta_per_ug_m3": float(pm_slopes[0]), "nox_gwp100_kg_co2e_per_kg_no2": nox_factor,
        "emission_latitude_bands": bands, "ozone_risk_per_10_ppbv_with_95ci": OZONE_RISK,
        "pm_risk_per_10_ug_m3_with_95ci": PM_RISK, "vsl_weibull_shape": VSL_WEIBULL_SHAPE,
        "vsl_weibull_scale_usd_2024": VSL_WEIBULL_SCALE, "central_discount_rate_percent": CENTRAL_RATE,
    }
    report["assumptions"] = [
        "Sets 1–3 supply the route emissions, NOx-driven concentration fields and signed contrail forcing.",
        "Fuel burn, combustion CO2 and contrail forcing are equal for both fuels. SAF particle mass is undetermined.",
        "Direct soot and sulphate exposure, lifecycle CO2 and SAF-induced contrail changes are outside this valuation.",
        "The cruise NOx climate response uses the latitude of emission and a constant NOx index along the route.",
        "Annual mean surface ozone approximates annual mean daily maximum 8-hour ozone.",
        "Ages 30+ account for 65% of each cell. The tutorial baseline mortality rates apply to the no-route population.",
        "Ozone respiratory and PM2.5 all-cause impacts are valued as separate endpoints and may overlap.",
        "US cohort risks and a common US-reference VSL are transferred worldwide.",
        "The comparison uses the same sampled risk slopes and VSL in both fuels and at every discount rate.",
        "The three inputs are sampled independently. Each discount rate is a separate policy scenario.",
    ]
    health_cost_draws = {}
    death_intervals = {}
    for name, emission_fraction in (("bau", 1.0), ("saf", SAF_NOX_FRACTION)):
        ozone = gridded_deaths(o3_slopes, ozone_ppbv * emission_fraction, adults * OZONE_BASELINE_RATE)
        pm = gridded_deaths(pm_slopes, pm_ug_m3 * emission_fraction, adults * PM_BASELINE_RATE)
        climate = dict(basic[name]["annual_gwp100_tco2e"])
        climate["nox"] = basic[name]["annual_cruise_inventory"]["nox_kg_no2_basis"] * nox_factor / 1000
        central = value_impacts({"ozone": float(ozone[0]), "pm25": float(pm[0])}, climate,
                               basic["annual_available_seat_km"], VSL_USD_2024, SCC_USD_2024_PER_TONNE)
        report[name] = {**basic[name], **central}
        # Index zero holds the published point estimate. Only sampled risks enter the uncertainty interval.
        health_cost_draws[name] = (ozone[1:] + pm[1:]) * vsl
        death_intervals[name] = {"ozone": percentiles(ozone[1:]), "pm25": percentiles(pm[1:])}

    comparison = fuel_comparison(report["bau"], report["saf"])
    report["fuel_comparison"] = comparison
    premium = comparison["incremental_fuel_spend_usd_2024"]
    avoided_endpoints = math.fsum(
        report["bau"]["attributable_deaths_per_year"][key] - report["saf"]["attributable_deaths_per_year"][key]
        for key in ("ozone", "pm25")
    )
    central_climate_saving = report["bau"]["total_climate_cost_usd_2024"] - report["saf"]["total_climate_cost_usd_2024"]
    comparison["break_even_vsl_at_central_risks_usd_2024"] = (
        max(0.0, premium - central_climate_saving) / avoided_endpoints if avoided_endpoints > 0 else None
    )
    avoided_health = health_cost_draws["bau"] - health_cost_draws["saf"]
    bau_tonnes = report["bau"]["total_annual_gwp100_tco2e"]
    saf_tonnes = report["saf"]["total_annual_gwp100_tco2e"]
    scenarios = []
    for rate, price_2020 in SCC_2020_BY_RATE.items():
        scc = SCC_USD_2024_PER_TONNE * price_2020 / SCC_2020_BY_RATE[CENTRAL_RATE]
        avoided_climate = (bau_tonnes - saf_tonnes) * scc
        avoided = avoided_health + avoided_climate
        net = avoided - premium
        positive = int(np.count_nonzero(net > 0))
        if rate == CENTRAL_RATE:
            central_premium_draws = avoided / fuel_kg
        scenarios.append({
            "discount_rate_percent": rate, "scc_usd_2024_per_tonne": scc,
            "bau_damage_usd_per_year": percentiles(health_cost_draws["bau"] + bau_tonnes * scc),
            "saf_damage_usd_per_year": percentiles(health_cost_draws["saf"] + saf_tonnes * scc),
            "avoided_climate_damage_usd_per_year": avoided_climate,
            "avoided_total_damage_usd_per_year": percentiles(avoided),
            "net_benefit_usd_per_year": percentiles(net),
            "break_even_premium_usd_per_kg": percentiles(avoided / fuel_kg),
            "positive_net_draws": positive, "positive_net_fraction": positive / draws,
        })
    report["uncertainty"] = {
        "draws": draws, "seed": seed, "mortality_per_year": death_intervals,
        "avoided_health_damage_usd_per_year": percentiles(avoided_health), "discount_scenarios": scenarios,
    }
    report["basic_fuel_comparison"] = basic["fuel_comparison"]
    return report, central_premium_draws


def format_advanced_results(report):
    text = format_numerical_results(report, "Advanced Set 4 | central inputs, 2% discount rate")
    uncertainty = report["uncertainty"]
    lines = [
        "", f"Paired Monte Carlo | {uncertainty['draws']:,} draws | seed {uncertainty['seed']}",
        "P2.5 and P97.5 bound the middle 95% of draws under the stated input assumptions.",
        "Rate   SCC (2024 USD/t)      Net benefit after premium (2024 USD/year)       Positive draws",
        "                                   P2.5          median          P97.5",
    ]
    for scenario in uncertainty["discount_scenarios"]:
        net = scenario["net_benefit_usd_per_year"]
        lines.append(f"{scenario['discount_rate_percent']:>3.1f}%  {scenario['scc_usd_2024_per_tonne']:>16,.2f}"
                     f"  {net['p2.5']:>15,.0f} {net['median']:>15,.0f} {net['p97.5']:>15,.0f}"
                     f"     {scenario['positive_net_draws']}/{uncertainty['draws']}")
    basic_net = report["basic_fuel_comparison"]["net_benefit_after_premium_usd_2024"]
    lines.append(f"Basic net benefit for comparison [2024 USD/year] = {basic_net:,.0f}")
    vsl_threshold = report["fuel_comparison"]["break_even_vsl_at_central_risks_usd_2024"]
    if vsl_threshold is not None:
        lines.append(f"Break-even VSL at central health risks and 2% [2024 USD] = {vsl_threshold:,.0f}")
    return text + "\n".join(lines) + "\n"


def plot_break_even(premiums, actual_premium, path):
    """Plot the decision threshold distribution with the extra price specified in v3."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 3.9), layout="constrained")
    ax.hist(premiums, bins=60, weights=np.full(premiums.size, 100 / premiums.size),
            color="#318887", edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(premiums), color="#183e48", linestyle="--", linewidth=1.7,
               label=f"Median break-even premium  ${np.median(premiums):.3f}/kg")
    ax.axvline(actual_premium, color="#9e3c24", linewidth=2,
               label=f"Coursework fuel premium  ${actual_premium:.3f}/kg")
    ax.set(xlabel="Additional SAF price covered by avoided damage (2024 USD/kg)",
           ylabel="Share of simulations per bin (%)", title="LHR–BOS annual operations · 2% discount rate")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_advanced_impacts(basic, grid, *, population_path, composition_dir, basic_dir, results_dir,
                         draws=DEFAULT_DRAWS, seed=DEFAULT_SEED):
    """Use the current run's maps and inputs, and write the assessed advanced result folder."""
    with np.load(Path(composition_dir) / "surface_changes.npz", allow_pickle=False) as surface:
        counts = read_population(population_path, surface["cs_area"])
        report, premiums = evaluate_set4(basic, grid, surface["ozone_change_pptv"] / 1000,
                                         surface["pm25_change_ng_m3"] / 1000, counts, draws=draws, seed=seed)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    fuel_kg = report["bau"]["annual_cruise_inventory"]["fuel_burn_kg"]
    actual_premium = report["fuel_comparison"]["incremental_fuel_spend_usd_2024"] / fuel_kg
    with TemporaryDirectory(dir=results_dir) as temporary:
        stage = Path(temporary)
        for name in ("Fuelburn.png", "Ozone.png", "PM.png"):
            shutil.copyfile(Path(basic_dir) / name, stage / name)
        plot_break_even(premiums, actual_premium, stage / "SAF_break_even.png")
        (stage / "numerical.dat").write_text(format_advanced_results(report), encoding="utf-8")
        (stage / "impacts.json").write_text(json.dumps(report, indent=2, allow_nan=False,
                                                     ensure_ascii=False) + "\n", encoding="utf-8")
        for path in stage.iterdir():
            path.replace(results_dir / path.name)
    return report
