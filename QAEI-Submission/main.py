"""QAEI coursework assessment for the Heathrow-Boston route.

Run python main.py path/to/data for the basic assessment and advanced Set 4.
With no path, the script looks for data/ beside main.py.
"""

import argparse
import json
from pathlib import Path

from emissions import calculate_cruise_emissions
from mission import load_data, scenario_mission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path, nargs="?",
                        help="Course input directory (Emissions/, GC_Output/ and QAEI_Contrails/ for a full run).")
    parser.add_argument("--scenario", choices=["all", "budget", "premium", "legacy"],
                        help="Select a route for a mission or custom stage run")
    parser.add_argument("--cruise-temperature-k", type=float,
                        help="Assumed constant temperature; no default is silently imposed")
    parser.add_argument("--days-per-year", type=int, default=365)
    parser.add_argument("--emissions-config", type=Path,
                        help="JSON file with the scenario's cruise, mass and fuel assumptions")
    parser.add_argument("--fuel-grid-dir", type=Path,
                        help="Write fuel_grid.csv and Fuelburn.png using the emissions config")
    parser.add_argument("--composition", nargs=2, type=Path, metavar=("CASE_NPZ", "BASELINE_NPZ"),
                        help="Calculate Set 2 using the confirmed GEOS-Chem case and baseline")
    parser.add_argument("--composition-grid", type=Path,
                        help="Confirmed C48 grid path (default: data_root/GC_Output/c48_grid.nc4)")
    parser.add_argument("--contrails", action="store_true",
                        help="Calculate Set 3 from the monthly files in data_root/QAEI_Contrails/")
    parser.add_argument("--output", type=Path, default=Path("Working_Results/mission_summary.json"))
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    bundled = args.data_root is None
    args.data_root = args.data_root or project / "data"
    full_assessment = all(value is None for value in (
        args.scenario, args.emissions_config, args.composition, args.composition_grid,
        args.cruise_temperature_k, args.fuel_grid_dir,
    )) and not args.contrails
    if full_assessment or (bundled and args.scenario is None and args.emissions_config is None):
        args.emissions_config = project / "legacy_cruise_assumptions.json"
        gc_output = args.data_root / "GC_Output"
        args.composition = args.composition or (
            gc_output / "atlantic_data_v2.npz", gc_output / "base_data_v2.npz"
        )
        args.fuel_grid_dir = args.fuel_grid_dir or args.output.parent
        args.contrails = True
    basic_dir = Path("Results_Basic")
    advanced_dir = Path("Results_Advanced")
    if args.fuel_grid_dir is not None and args.emissions_config is None:
        parser.error("--fuel-grid-dir requires --emissions-config to calculate annual fuel burn.")
    if args.composition is not None and args.emissions_config is None:
        parser.error("--composition requires --emissions-config to calculate annual NOx.")
    if args.composition_grid is not None and args.composition is None:
        parser.error("--composition-grid requires --composition.")
    for folder in ["Emissions", "GC_Output"]:
        if not (args.data_root / folder).is_dir():
            parser.error(f"Expected {folder}/ inside {args.data_root}")
    data = load_data()
    config = None
    selected = args.scenario or "all"
    temperature_k = args.cruise_temperature_k
    try:
        if args.emissions_config:
            config = json.loads(args.emissions_config.read_text(encoding="utf-8"))
            selected = args.scenario or config["scenario"]
            if selected not in data["scenarios"] or selected != config["scenario"]:
                raise ValueError("Choose one scenario matching the emissions config.")
            if temperature_k is None:
                temperature_k = config["cruise_temperature_k"]
            else:
                config = {**config, "input_sources": {
                    **config.get("input_sources", {}),
                    "cruise_temperature_k": "Command-line temperature override.",
                }}
        names = list(data["scenarios"]) if selected == "all" else [selected]
        missions = [scenario_mission(data, name, temperature_k,
                                     args.days_per_year) for name in names]
        if config is not None:
            missions[0]["cruise_emissions"] = calculate_cruise_emissions(
                missions[0], data["scenarios"][selected], config
            )
        if args.fuel_grid_dir is not None:
            from fuel_grid import grid_cruise_fuel, write_fuel_grid_outputs

            annual_fuel_kg = missions[0]["cruise_emissions"]["annual"]["fuel_burn_kg"]
            grid = grid_cruise_fuel(missions[0], annual_fuel_kg, config["cruise_altitude_m"])
            write_fuel_grid_outputs(grid, missions[0], args.fuel_grid_dir)
        if args.composition is not None:
            from composition import run_composition

            mission = missions[0]
            annual_nox = mission["cruise_emissions"]["annual"]["nox_kg_no2_basis"]
            grid_path = args.composition_grid or args.data_root / "GC_Output" / "c48_grid.nc4"
            composition_dir = args.output.parent / "Composition"
            mission["composition"] = run_composition(
                mission, annual_nox, *args.composition, grid_path, composition_dir
            )
        if args.contrails:
            from contrails import run_contrails

            contrail_dir = args.output.parent / "Contrails"
            for mission in missions:
                target = contrail_dir / mission["dataset_code_per_v3"] if len(missions) > 1 else contrail_dir
                mission["contrails"] = run_contrails(
                    mission, args.data_root / "QAEI_Contrails", target
                )
        if full_assessment:
            from advanced_impacts import run_advanced_impacts
            from basic_results import run_basic_impacts

            mission = missions[0]
            mission["impacts"] = run_basic_impacts(
                mission, mission["cruise_emissions"]["annual"], mission["composition"], mission["contrails"],
                population_path=gc_output / "Population_2015_c48.nc", fuel_grid_dir=args.fuel_grid_dir,
                composition_dir=composition_dir, results_dir=basic_dir,
            )
            mission["advanced_impacts"] = run_advanced_impacts(
                mission["impacts"], grid, population_path=gc_output / "Population_2015_c48.nc",
                composition_dir=composition_dir, basic_dir=basic_dir, results_dir=advanced_dir,
            )
    except (KeyError, OSError, TypeError, ValueError, OverflowError, ImportError) as error:
        parser.error(str(error))
    summary = {
        "scope": "Mission-stage checkpoint only; no environmental impacts calculated",
        "scenario_selection": "Comparing all three routes" if selected == "all" else selected,
        "sources": data["sources"],
        "missions": missions,
        "remaining_inputs": data["remaining_inputs"],
    }
    if config is not None:
        summary["scope"] = "Provisional cruise fuel and emissions with the supplied assumptions"
        summary["remaining_inputs"] = [
            "Use the documented cruise mass, atmospheric and nvPM assumptions when interpreting results.",
            "Run the basic GEOS-Chem composition calculation with the matching case and baseline.",
            "Run the complete basic assessment to include downstream impacts.",
        ]
    if args.composition is not None:
        composition = missions[0]["composition"]
        if "global_ozone_change_tg" in composition:
            summary["scope"] = "Provisional cruise emissions and basic GEOS-Chem composition"
        summary["remaining_inputs"] = [summary["remaining_inputs"][0],
                                       *composition["issues"], summary["remaining_inputs"][-1]]
    if args.contrails:
        if config is None:
            summary["scope"] = "Mission geometry and basic contrail climate impact"
        else:
            summary["scope"] += " with basic contrail climate impact"
    if full_assessment:
        summary["scope"] = "Basic Sets 1–4 and advanced Set 4 for Heathrow–Boston, including BAU and SAF"
        summary["remaining_inputs"] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary["scope"])
    for mission in missions:
        text = f"{mission['route']}: {mission['one_way_distance_km']:.2f} km one way"
        if "one_way_cruise_time_h" in mission:
            text += f", {mission['one_way_cruise_time_h']:.3f} h at assumed {temperature_k:g} K"
        else:
            text += "; cruise time needs a temperature"
        print(text)
        if config is not None:
            per_leg = mission["cruise_emissions"]["one_way"]
            print(f"  Fuel {per_leg['fuel_burn_kg']:,.1f} kg, CO2 {per_leg['co2_kg']:,.1f} kg, "
                  f"NOx {per_leg['nox_kg_no2_basis']:,.2f} kg per leg")
        if args.contrails:
            contrails = mission["contrails"]
            percent = contrails["flight_percentages"]
            print(f"  Contrails: {percent['warming']:.2f}% warming, "
                  f"{percent['cooling']:.2f}% cooling, {percent['zero']:.2f}% zero forcing")
            print(f"  Contrail climate impact: {contrails['annual_contrail_gwp100_tco2e']:+,.1f} t CO2e/year (GWP100)")
    print(f"Saved {args.output}")
    if args.fuel_grid_dir is not None:
        print(f"Saved fuel_grid.csv and Fuelburn.png in {args.fuel_grid_dir}")
    if args.contrails:
        print(f"Saved monthly contrail results in {contrail_dir}")
    if args.composition is not None:
        print(f"Composition — {composition['status']}")
        print(f"Annual NOx scaling factor = {composition['nox_scale']:.8f}")
        for issue in composition["issues"]:
            print(f"- {issue}")
        if "global_ozone_change_tg" in composition:
            print(f"Global ozone change = {composition['global_ozone_change_tg']:+.6g} Tg")
        if composition["outputs"]:
            print(f"Saved composition results in {composition_dir}")
        else:
            raise SystemExit(2)
    if full_assessment:
        bau = missions[0]["impacts"]["bau"]
        print(f"Annual BAU climate impact: {bau['total_annual_gwp100_tco2e']:+,.1f} t CO2e")
        print(f"Annual BAU environmental cost: {bau['total_environmental_cost_usd_2024']:,.0f} USD (2024)")
        print(f"Saved {basic_dir / 'numerical.dat'} and the three BAU maps")
        advanced = missions[0]["advanced_impacts"]
        net = advanced["fuel_comparison"]["net_benefit_after_premium_usd_2024"]
        print(f"Advanced Set 4 net benefit of SAF at central inputs: {net:+,.0f} USD/year (2024)")
        print(f"Saved {advanced_dir / 'numerical.dat'}, the three BAU maps and the SAF break-even plot")


if __name__ == "__main__":
    main()
