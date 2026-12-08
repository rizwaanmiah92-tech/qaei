"""Constant-condition cruise fuel and emissions for a documented scenario."""

from bisect import bisect_left
import math


# Takeoff, climb-out, approach and idle. EUROCONTROL EEC/SEE/2006/006, p. 30.
INSTALLATION_FACTORS = (1.010, 1.013, 1.020, 1.100)


def cruise_fuel(lift_to_drag, distance_m, mass_kg, lower_heating_value_j_kg,
                overall_efficiency, *, mass_at="start"):
    """Tutorial 1 slide 7. Mass defaults to cruise-start mass; the mission supplies end mass."""
    positive = (mass_kg, lift_to_drag, lower_heating_value_j_kg, overall_efficiency)
    if (not math.isfinite(distance_m) or distance_m < 0
            or not all(math.isfinite(value) and value > 0 for value in positive)
            or overall_efficiency > 1):
        raise ValueError("Use finite cruise inputs, positive mass/L-D/heating value, and 0 < efficiency <= 1.")
    exponent = 9.81 * distance_m / (lift_to_drag * lower_heating_value_j_kg * overall_efficiency)
    if mass_at == "start":
        return -mass_kg * math.expm1(-exponent)
    if mass_at == "end":
        return mass_kg * math.expm1(exponent)
    raise ValueError("mass_at must be start or end.")


def cruise_fuel_from_end_mass(distance_m, end_mass_kg, lift_to_drag,
                             lower_heating_value_j_kg, overall_efficiency):
    return cruise_fuel(lift_to_drag, distance_m, end_mass_kg, lower_heating_value_j_kg,
                       overall_efficiency, mass_at="end")


def calc_LTO(ei_vec, fuel_flow_vec, *, engines=1):
    """T1 slide 5. Return kg fuel and emissions in EI numerator units per LTO cycle.

    Supply EI per kg fuel and per-engine flows in kg/s in engine-card order.
    """
    if not isinstance(engines, int) or engines < 1:
        raise ValueError("Supply a positive engine count.")
    fuel, emissions = 0.0, 0.0
    for ei, flow, minutes in zip(ei_vec, fuel_flow_vec, (0.7, 2.2, 4, 26), strict=True):
        if not all(math.isfinite(v) and v >= 0 for v in (ei, flow)):
            raise ValueError("LTO flow and emission indices must be finite and non-negative.")
        mode_fuel = engines * flow * 60 * minutes
        fuel += mode_fuel
        emissions += mode_fuel * ei
    return fuel, emissions


def log_log_emission_index(flow_kg_s, reference_flows_kg_s, reference_indices):
    """Interpolate adjacent positive EI values on logarithmic axes."""
    pairs = sorted(zip(reference_flows_kg_s, reference_indices, strict=True))
    if len(pairs) < 2 or any(
        not math.isfinite(flow) or flow <= 0 or not math.isfinite(index) or index < 0
        for flow, index in pairs
    ):
        raise ValueError("Supply at least two positive reference flows with finite, non-negative indices.")
    flows = [flow for flow, _ in pairs]
    if len(set(flows)) != len(flows):
        raise ValueError("Reference fuel flows must be distinct.")
    if not math.isfinite(flow_kg_s) or not flows[0] <= flow_kg_s <= flows[-1]:
        raise ValueError(
            f"Equivalent fuel flow {flow_kg_s:.5g} kg/s is outside the engine table "
            f"[{flows[0]:.5g}, {flows[-1]:.5g}] kg/s. Check the cruise inputs and the engine method."
        )
    upper = bisect_left(flows, flow_kg_s)
    if flows[upper] == flow_kg_s:
        return pairs[upper][1]
    flow_low, index_low = pairs[upper - 1]
    flow_high, index_high = pairs[upper]
    if index_low == 0 or index_high == 0:
        raise ValueError("This interval has a zero emission index and requires a documented zero-value treatment.")
    fraction = math.log(flow_kg_s / flow_low) / math.log(flow_high / flow_low)
    return index_low * (index_high / index_low) ** fraction


def NOx_EI(ei_vec, mach, temperature_k, pressure_pa, flow_per_engine, *,
           reference_flows, specific_humidity, diagnostics=False):
    """T1 slides 9–11. Return BFFM2 cruise NOx EI in g/kg fuel.

    reference_flows are installation-corrected engine-card flows in kg/s.
    diagnostics=True also returns the intermediate values printed in the notebook.
    """
    theta = temperature_k / 288.15
    delta = pressure_pa / 101325
    equivalent_flow = flow_per_engine * theta ** 3.8 / delta * math.exp(0.2 * mach ** 2)
    reference_ei = log_log_emission_index(equivalent_flow, reference_flows, ei_vec)
    humidity_factor = math.exp(-19 * (specific_humidity - 0.0063))
    cruise_ei = reference_ei * math.sqrt(delta ** 1.02 / theta ** 3.3) * humidity_factor
    if diagnostics:
        return cruise_ei, reference_ei, equivalent_flow, humidity_factor, theta, delta
    return cruise_ei


def nvPM_EI(engine, equivalent_flow, reference_flows):
    """T1 slide 12, basic method. Return mg/kg and particles/kg at matched reference flow."""
    mass = log_log_emission_index(equivalent_flow, reference_flows, engine["nvPM_mass_EI_mg_kg_fuel"])
    number = log_log_emission_index(equivalent_flow, reference_flows, engine["nvPM_number_EI_particles_kg_fuel"])
    return mass, number


def calculate_cruise_emissions(mission, scenario, assumptions):
    """Use the mission geometry and a stated atmosphere to calculate the inventory."""
    aircraft = scenario["aircraft"]
    engine = scenario["engine"]
    passenger_mass = assumptions["mass_per_passenger_with_bags_kg"]
    freight_mass = assumptions["additional_freight_kg"]
    empty_mass = assumptions["operating_empty_mass_kg"]
    remaining_fuel = assumptions["fuel_remaining_at_cruise_end_kg"]
    altitude_m = assumptions["cruise_altitude_m"]
    pressure_pa = assumptions["cruise_pressure_pa"]
    humidity = assumptions["specific_humidity_kg_kg"]
    if not all(math.isfinite(value) and value >= 0 for value in
               (passenger_mass, freight_mass, remaining_fuel, altitude_m)) or (
                   not math.isfinite(empty_mass) or empty_mass <= 0
               ):
        raise ValueError("Supply a positive empty mass and non-negative finite payload, fuel allowance and altitude.")
    if not math.isfinite(pressure_pa) or pressure_pa <= 0 or not 0 <= humidity < 1:
        raise ValueError("Use positive cruise pressure in Pa and specific humidity in kg/kg in [0, 1).")
    if altitude_m > aircraft["cruise_ceiling_ft"] * 0.3048:
        raise ValueError("The assumed altitude exceeds the aircraft card's cruise ceiling.")

    payload_kg = mission["mean_passengers_per_flight"] * passenger_mass + freight_mass
    end_mass_kg = empty_mass + payload_kg + remaining_fuel
    fuel_kg = cruise_fuel_from_end_mass(
        mission["one_way_distance_km"] * 1000, end_mass_kg,
        aircraft["cruise_lift_to_drag"], assumptions["fuel_lower_heating_value_j_kg"],
        assumptions["overall_efficiency"],
    )
    start_mass_kg = end_mass_kg + fuel_kg
    start_fuel_kg = fuel_kg + remaining_fuel
    mass_margin_kg = aircraft["max_takeoff_mass_kg"] - start_mass_kg
    capacity_margin_kg = aircraft["fuel_capacity_kg"] - start_fuel_kg
    if mass_margin_kg < 0 or capacity_margin_kg < 0:
        raise ValueError("Cruise-start mass or fuel on board exceeds the aircraft card limit.")

    cruise_time_s = mission["one_way_cruise_time_h"] * 3600
    if cruise_time_s <= 0:
        raise ValueError("Cruise emissions require positive flight time.")
    fuel_flow_kg_s = fuel_kg / cruise_time_s
    # Fuel burn covers the whole aircraft, but each certification flow is for one engine.
    engine_flow_kg_s = fuel_flow_kg_s / engine["count"]
    reference_flows = [flow * factor for flow, factor in zip(
        engine["fuel_flow_kg_s_per_engine"], INSTALLATION_FACTORS, strict=True
    )]
    nox_ei, nox_reference_ei, equivalent_flow, humidity_factor, theta, delta = NOx_EI(
        engine["NOx_EI_g_kg_fuel"], mission["cruise_mach_given"], mission["cruise_temperature_k_assumed"],
        pressure_pa, engine_flow_kg_s, reference_flows=reference_flows, specific_humidity=humidity,
        diagnostics=True,
    )
    nvpm_mass_ei, nvpm_number_ei = nvPM_EI(engine, equivalent_flow, reference_flows)

    co2_ei = assumptions["co2_ei_kg_per_kg_fuel"]
    water_ei = assumptions["water_ei_kg_per_kg_fuel"]
    sulphur_content = assumptions["fuel_sulphur_mass_fraction"]
    sulphur_to_so2 = assumptions["sulphur_fraction_to_so2"]
    if (not all(math.isfinite(value) and value >= 0 for value in (co2_ei, water_ei))
            or not 0 <= sulphur_content <= 1 or not 0 <= sulphur_to_so2 <= 1):
        raise ValueError("Use finite non-negative combustion factors and sulphur fractions in [0, 1].")
    one_way = {
        "fuel_burn_kg": fuel_kg,
        "co2_kg": fuel_kg * co2_ei,
        "water_vapour_kg": fuel_kg * water_ei,
        "so2_kg": fuel_kg * sulphur_content * sulphur_to_so2 * (64 / 32),
        "sulphate_kg": fuel_kg * sulphur_content * (1 - sulphur_to_so2) * (96 / 32),
        "nox_kg_no2_basis": fuel_kg * nox_ei / 1000,
        "nvpm_mass_kg": fuel_kg * nvpm_mass_ei / 1e6,
        "nvpm_number_particles": fuel_kg * nvpm_number_ei,
    }
    return {
        "assumptions": {**assumptions, "cruise_temperature_k": mission["cruise_temperature_k_assumed"]},
        "payload_kg": payload_kg,
        "cruise_start_mass_kg": start_mass_kg,
        "cruise_end_mass_kg": end_mass_kg,
        "fuel_on_board_at_cruise_start_kg": start_fuel_kg,
        "mass_margin_to_mtow_at_cruise_start_kg": mass_margin_kg,
        "fuel_capacity_margin_at_cruise_start_kg": capacity_margin_kg,
        "whole_aircraft_mean_fuel_flow_kg_s": fuel_flow_kg_s,
        "mean_fuel_flow_per_engine_kg_s": engine_flow_kg_s,
        "equivalent_reference_flow_per_engine_kg_s": equivalent_flow,
        "reference_fuel_flows_corrected_kg_s": reference_flows,
        "theta": theta,
        "delta": delta,
        "nox_reference_ei_g_kg_fuel": nox_reference_ei,
        "nox_humidity_factor": humidity_factor,
        "nox_cruise_ei_g_kg_fuel": nox_ei,
        "nvpm_mass_ei_mg_kg_fuel": nvpm_mass_ei,
        "nvpm_number_ei_particles_kg_fuel": nvpm_number_ei,
        "nvpm_method": "Provisional BFFM2-style equivalent-flow matching with log-log interpolation and unchanged indices at altitude.",
        "one_way": one_way,
        "annual": {key: value * mission["annual_one_way_flights"] for key, value in one_way.items()},
        "annualisation_assumption": "The outbound and return legs have equal fuel use and emission indices in this calculation.",
    }
