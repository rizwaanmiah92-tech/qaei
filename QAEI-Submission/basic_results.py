"""Write the v3 basic numerical results and the three required BAU maps."""

import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from impacts import compare_fuels, read_population


def format_numerical_results(report, assessment_name="Basic assessment"):
    """Return the labelled annual results in a plain-text table."""
    bau, saf = report["bau"], report["saf"]
    rows = []

    def row(label, a, b):
        def number(value):
            return "undetermined" if value is None else f"{value:.12g}"
        rows.append(f"{label:<64} {number(a):>19} {number(b):>19}")

    inventory_fields = (
        ("Cruise fuel burn [kg/year]", "fuel_burn_kg"),
        ("Cruise CO2 [kg/year]", "co2_kg"),
        ("Cruise NOx as NO2 [kg/year]", "nox_kg_no2_basis"),
        ("Cruise nvPM number [particles/year]", "nvpm_number_particles"),
        ("Cruise nvPM mass [kg/year]", "nvpm_mass_kg"),
        ("Cruise SO2 [kg/year]", "so2_kg"),
        ("Cruise sulphate [kg/year]", "sulphate_kg"),
    )
    for label, key in inventory_fields:
        row(label, bau["annual_cruise_inventory"][key], saf["annual_cruise_inventory"][key])
    for label, key in (
        ("Global ozone burden change [Tg]", "global_ozone_change_tg"),
        ("Population-weighted surface ozone change [ppbv]", "population_weighted_ozone_change_ppbv"),
        ("Population-weighted surface PM2.5 change [ug/m3]", "population_weighted_pm25_change_ug_m3"),
    ):
        row(label, bau[key], saf[key])
    for key, label in (("ozone", "Ozone respiratory"), ("pm25", "PM2.5 all-cause")):
        row(f"{label} mortality [expected deaths/year]", bau["attributable_deaths_per_year"][key],
            saf["attributable_deaths_per_year"][key])
    for key, label in (("co2", "CO2"), ("nox", "NOx"), ("contrails", "Contrails")):
        row(f"Climate impact, {label} [t CO2e/year, GWP100]",
            bau["annual_gwp100_tco2e"][key], saf["annual_gwp100_tco2e"][key])
    row("Climate impact, CO2 + NOx [t CO2e/year, GWP100]",
        bau["annual_gwp100_tco2e"]["co2"] + bau["annual_gwp100_tco2e"]["nox"],
        saf["annual_gwp100_tco2e"]["co2"] + saf["annual_gwp100_tco2e"]["nox"])
    row("Climate impact, total [t CO2e/year, GWP100]",
        bau["total_annual_gwp100_tco2e"], saf["total_annual_gwp100_tco2e"])
    for sign, value in report["flight_percentages"].items():
        row(f"Contrails, net {sign} [% of all annual legs]", value, value)
    for group, sources in (("climate", (("co2", "CO2"), ("nox", "NOx"), ("contrails", "Contrails"))),
                           ("health", (("ozone", "Ozone"), ("pm25", "PM2.5")))):
        for key, label in sources:
            row(f"{label} {group} cost [2024 USD/year]",
                bau[f"annual_{group}_cost_usd_2024"][key], saf[f"annual_{group}_cost_usd_2024"][key])
    for label, key in (
        ("Climate cost [2024 USD/year]", "total_climate_cost_usd_2024"),
        ("Air quality cost [2024 USD/year]", "total_health_cost_usd_2024"),
        ("Total environmental cost [2024 USD/year]", "total_environmental_cost_usd_2024"),
        ("Environmental cost per available seat-km [2024 USD/ASK]", "environmental_cost_usd_2024_per_available_seat_km"),
        ("Climate share of total environmental cost [%]", "climate_share_of_environmental_cost_percent"),
    ):
        row(label, bau[key], saf[key])
    economics = report["fuel_comparison"]
    row("Fuel spend, separate from environmental cost [2024 USD/year]",
        economics["bau_fuel_spend_usd_2024"], economics["saf_fuel_spend_usd_2024"])
    lines = [
        f"{assessment_name} | {report['route']} | {report['aircraft']} | {report['annual_one_way_flights']} legs/year",
        f"Population grid: 2015 | Contrail weather: {report['contrail_reference_year']} | Monetary basis: 2024 USD",
        f"Global population: {report['population_2015']:,.0f} | Estimated age 30+: {report['population_30_plus_estimate']:,.0f}",
        "BAU = conventional jet fuel. Positive costs are damages. The three maps show BAU.",
        "",
        f"{'Quantity':<64} {'BAU':>19} {'SAF':>19}", *rows, "",
        "Switch from BAU to SAF, using the coursework price multiple",
        f"Avoided environmental damage [2024 USD/year] = {economics['avoided_environmental_damage_usd_2024']:.12g}",
        f"Additional fuel spend [2024 USD/year] = {economics['incremental_fuel_spend_usd_2024']:.12g}",
        f"Net benefit after fuel premium [2024 USD/year] = {economics['net_benefit_after_premium_usd_2024']:.12g}",
    ]
    threshold = economics["break_even_premium_usd_2024_per_kg"]
    if threshold is not None:
        lines.append(f"Break-even additional price [2024 USD/kg fuel] = {threshold:.12g}")
    return "\n".join([*lines, "", *report["assumptions"]]) + "\n"


def run_basic_impacts(mission, annual, composition, contrails, *, population_path,
                      fuel_grid_dir, composition_dir, results_dir):
    """Use outputs from this run of Sets 1–3, then publish the basic results together."""
    if composition["status"] != "Complete":
        raise ValueError("Complete Set 2 before calculating impacts. " + " ".join(composition["issues"]))
    if (mission["route"] != composition["route"] or mission["route"] != contrails["route"]
            or mission["annual_one_way_flights"] != contrails["annual_one_way_flights"]
            or not math.isclose(annual["nox_kg_no2_basis"], composition["annual_nox_kg_no2_basis"], rel_tol=1e-12)):
        raise ValueError("The mission, annual emissions, composition and contrails must describe the same run.")

    composition_dir = Path(composition_dir)
    with np.load(composition_dir / "surface_changes.npz", allow_pickle=False) as surface:
        counts = read_population(population_path, surface["cs_area"])
        report = compare_fuels(
            mission, annual, composition["global_ozone_change_tg"], contrails,
            surface["ozone_change_pptv"], surface["pm25_change_ng_m3"], counts,
        )
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results_dir) as temporary:
        stage = Path(temporary)
        for source in (Path(fuel_grid_dir) / "Fuelburn.png", composition_dir / "Ozone.png", composition_dir / "PM.png"):
            shutil.copyfile(source, stage / source.name)
        (stage / "impacts.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        (stage / "numerical.dat").write_text(format_numerical_results(report), encoding="utf-8")
        for path in stage.iterdir():
            path.replace(results_dir / path.name)
    return report
