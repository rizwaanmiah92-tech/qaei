"""Inspect the supplied files by content, preserving their original bytes.

Run: python3 audit_inputs.py path/to/data --output checks/input_audit.json
The data directory must contain Emissions/ and GC_Output/.
This reports evidence and blockers; it does not calculate airline impacts.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import h5py
import numpy as np

from fuel_grid import regular_global_cell_areas_m2


def json_value(value):
    """Convert metadata to portable JSON without non-standard NaN literals."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, float, int, bool)) or value is None:
        return value
    return str(value)


def array_summary(array):
    a = np.asarray(array)
    result = {"shape": list(a.shape), "dtype": str(a.dtype)}
    if np.issubdtype(a.dtype, np.number):
        finite = np.isfinite(a)
        result["all_finite"] = bool(finite.all())
        if finite.any():
            result.update(min=float(a[finite].min()), max=float(a[finite].max()))
    return result


def inspect_file(path):
    """Classify by signature and inspect numerical arrays and HDF5 metadata."""
    with path.open("rb") as stream:
        magic = stream.read(8)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"size_bytes": path.stat().st_size, "sha256": digest,
              "signature_hex": magic.hex()}
    if magic.startswith(b"PK"):
        result.update(format="NumPy NPZ", units_status="See the v3 brief for NPZ field units")
        with np.load(path, allow_pickle=False) as data:
            result["arrays"] = {name: array_summary(data[name]) for name in data.files}
            if "cs_area" in data:
                result["cs_area_sum_raw_units"] = float(data["cs_area"].sum())
    elif magic == b"\x89HDF\r\n\x1a\n":
        result["format"] = "HDF5 / NetCDF4-compatible container"
        with h5py.File(path, "r") as data:
            result["attributes"] = {k: json_value(v) for k, v in data.attrs.items()}
            arrays = {}
            skip_attrs = {"DIMENSION_LIST", "REFERENCE_LIST"}

            def describe(name, obj):
                if isinstance(obj, h5py.Dataset):
                    arrays[name] = {
                        **array_summary(obj[()]),
                        "attributes": {k: json_value(v) for k, v in obj.attrs.items()
                                       if k not in skip_attrs},
                    }
            data.visititems(describe)
            result["arrays"] = arrays
            if {"nox", "lat", "lon"}.issubset(data.keys()):
                units = json_value(data["nox"].attrs.get("units"))
                if units == "kg/m2/s" and data["nox"].shape[:1] == (1,):
                    try:
                        area = regular_global_cell_areas_m2(data["lat"][()], data["lon"][()])
                        annual_kg = float(np.sum(data["nox"][()] * area) * 365 * 24 * 3600)
                        result["NOx_integration_check"] = {
                            "annual_mass_kg": annual_kg,
                            "documented_reference_annual_mass_kg": 28_100_000,
                            "ratio_to_documented_reference": annual_kg / 28_100_000,
                            "assumptions": [
                                "Single time slice interpreted as annual mean, following the brief.",
                                "Sum all supplied vertical layers; flux units interpreted literally.",
                                "365 days, 6371 km spherical Earth, exact spherical 1-degree cell areas.",
                                "This diagnostic does not redefine the documented normalisation.",
                            ],
                        }
                    except ValueError as error:
                        result["NOx_integration_check"] = {"not_integrated": str(error)}
    else:
        result["format"] = "Unrecognised; not loaded"
    return result


def build_audit(data_root):
    for name in ("Emissions", "GC_Output"):
        if not (data_root / name).is_dir():
            raise ValueError(f"Missing directory: {data_root / name}")
    files = {}
    for name in ("Emissions", "GC_Output", "QAEI_Contrails"):
        directory = data_root / name
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.is_file():
                key = path.relative_to(data_root).as_posix()
                try:
                    files[key] = inspect_file(path)
                except (BadZipFile, EOFError, OSError, ValueError, KeyError) as error:
                    files[key] = {"read_error": str(error)}
    issues = [f"{path}: {result['read_error']}"
              for path, result in files.items() if "read_error" in result]
    grid = files.get("GC_Output/c48_grid.nc4", {}).get("arrays", {})
    if not any(name.lower() in {"lat", "latitude", "lats"} for name in grid):
        issues.append("Grid: no recognised latitude coordinates in c48_grid.nc4; inspect/obtain intended grid.")
    population = files.get("GC_Output/Population_2015_c48.nc", {}).get("arrays", {})
    if not any("pop" in name.lower() for name in population):
        issues.append("Population: no population variable identified in Population_2015_c48.nc.")
    response_fields = {"mean_sfc_O3", "mean_sfc_PM", "mean_global_O3", "cs_area"}
    for name in ("atlantic_data_v2.npz", "base_data_v2.npz"):
        response = files.get(f"GC_Output/{name}", {})
        if response.get("format") != "NumPy NPZ" or response_fields.difference(response.get("arrays", {})):
            issues.append(f"GEOS-Chem: {name} is missing or lacks the composition arrays.")
    if "nox" not in files.get("Emissions/ATLANTIC.nc", {}).get("arrays", {}):
        issues.append("Emissions: ATLANTIC.nc is missing or lacks the NOx flux.")
    missing_months = [f"{month:02d}" for month in range(1, 13)
                      if f"QAEI_Contrails/ATLANTIC_{month:02d}.npz" not in files]
    if missing_months:
        issues.append(f"Contrails: missing ATLANTIC months {', '.join(missing_months)}.")
    return {
        "status": "Input audit only; coursework impacts not calculated",
        "route_choice": "Heathrow-Boston (ATLANTIC)",
        "documented_units_per_v3_page_5": {
            "mean_sfc_O3": "mol/mol",
            "mean_sfc_PM": "microgram/m3",
            "mean_global_air_mass": "kg",
            "mean_global_O3": "kg ozone",
            "cs_area": "m2",
            "note": "Use the variable table for stored units. The prose also discusses other ozone diagnostics in ppbv and DU.",
        },
        "files": files,
        "unresolved_inputs": issues,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("checks/input_audit.json"))
    args = parser.parse_args()
    try:
        audit = build_audit(args.data_root)
    except ValueError as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Inspected {len(audit['files'])} files. Audit: {args.output}")
    for issue in audit["unresolved_inputs"]:
        print(f"- {issue}")


if __name__ == "__main__":
    main()
