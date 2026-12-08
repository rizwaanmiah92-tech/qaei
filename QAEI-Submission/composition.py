"""Basic Set 2 using matched annual GEOS-Chem response archives."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, is_zipfile

import numpy as np


REFERENCE_NOX_KG_NO2_BASIS = 28_100_000.0
C48_SHAPE = (6, 48, 48)
C48_VERTEX_SHAPE = (6, 49, 49)
RESPONSE_FIELDS = ("mean_sfc_O3", "mean_sfc_PM", "mean_global_O3", "cs_area")


@dataclass(frozen=True)
class CompositionResponse:
    """Signed, scaled changes and the cell areas of the shared C48 grid."""

    global_ozone_change_tg: float
    surface_ozone_change_pptv: np.ndarray
    surface_pm25_change_ng_m3: np.ndarray
    cell_area_m2: np.ndarray


def nox_scale(annual_nox_kg_no2_basis):
    """Fraction of the brief's annual reference inventory, both as NO₂ mass."""
    if not math.isfinite(annual_nox_kg_no2_basis) or annual_nox_kg_no2_basis < 0:
        raise ValueError("Annual NOx must be a finite, non-negative mass in kg on an NO2 basis.")
    return annual_nox_kg_no2_basis / REFERENCE_NOX_KG_NO2_BASIS


def read_response(path):
    """Load the fields and check the v3 NPZ schema by content."""
    if not is_zipfile(path):
        with path.open("rb") as source:
            signature = source.read(8)
        kind = "an HDF5 file" if signature == b"\x89HDF\r\n\x1a\n" else "a non-NPZ file"
        raise ValueError(f"{path.name} is {kind}. Supply a GEOS-Chem response NPZ.")
    with np.load(path, allow_pickle=False) as archive:
        fields = {}
        for name in RESPONSE_FIELDS:
            if name not in archive:
                raise ValueError(f"{path.name} is missing {name}.")
            values = _finite_array(archive[name], name)
            valid_shape = (values.shape == C48_SHAPE if name != "mean_global_O3"
                           else values.ndim == 4 and values.shape[0] > 0
                           and values.shape[1:] == C48_SHAPE)
            if not valid_shape:
                raise ValueError(f"{path.name} has unexpected dimensions for {name}: {values.shape}.")
            fields[name] = values
    if np.any(fields["cs_area"] <= 0):
        raise ValueError(f"{path.name} must contain positive cell areas in cs_area.")
    return fields


def calc_burden(cell_mass_kg):
    """T2 slides 9 and 17. Integrate supplied cell masses, returning kg."""
    return float(np.sum(cell_mass_kg, dtype=np.float64))


def calc_column(ozone_mass_kg, area_m2):
    """T2 slides 10 and 18. Annual ozone column in molecules/cm² from archived kg/cell."""
    mass = np.asarray(ozone_mass_kg, dtype=np.float64)
    area = np.asarray(area_m2, dtype=np.float64)
    if mass.ndim != area.ndim + 1 or mass.shape[1:] != area.shape or np.any(area <= 0):
        raise ValueError("Expected one vertical axis over matching positive horizontal cell areas.")
    return mass.sum(axis=0) / 0.048 * 6.02214076e23 / area / 1e4


def calculate_response(case, baseline, annual_nox_kg_no2_basis):
    """Scale case minus baseline using the raw units in the v3 variable table."""
    scale = nox_scale(annual_nox_kg_no2_basis)
    if case["mean_global_O3"].shape != baseline["mean_global_O3"].shape:
        raise ValueError("Case and baseline global ozone must have matching vertical levels.")
    if not np.allclose(case["cs_area"], baseline["cs_area"], rtol=1e-6, atol=0):
        raise ValueError("Case and baseline cell areas do not match in C48 face order.")

    # Subtract first in float64 because the annual perturbations are small.
    ozone_mass_change_kg = np.subtract(
        case["mean_global_O3"], baseline["mean_global_O3"], dtype=np.float64
    )
    ozone_surface = np.subtract(case["mean_sfc_O3"], baseline["mean_sfc_O3"], dtype=np.float64)
    pm_surface = np.subtract(case["mean_sfc_PM"], baseline["mean_sfc_PM"], dtype=np.float64)
    return CompositionResponse(
        global_ozone_change_tg=float(calc_burden(ozone_mass_change_kg) * scale / 1e9),
        surface_ozone_change_pptv=ozone_surface * (scale * 1e12),
        surface_pm25_change_ng_m3=pm_surface * (scale * 1e3),
        cell_area_m2=case["cs_area"],
    )


def read_c48_grid(path):
    """Read C48 geographic coordinates in the response file's face order."""
    import h5py

    if is_zipfile(path):
        source = np.load(path, allow_pickle=False)
    elif h5py.is_hdf5(path):
        source = h5py.File(path, "r")
    else:
        raise ValueError(f"{path.name} must be a NetCDF4/HDF5 file or an NPZ with C48 coordinates.")

    with source as data:
        lat_name, lon_name = "lat", "lon"
        if "lat_b" in data and "lon_b" in data:
            lat_name, lon_name = "lat_b", "lon_b"
        if lat_name not in data or lon_name not in data:
            raise ValueError(f"{path.name} has no C48 latitude and longitude coordinates.")
        lat = _finite_array(data[lat_name], lat_name)
        lon = _finite_array(data[lon_name], lon_name)
        area_name = "cs_area" if "cs_area" in data else "area"
        area = _finite_array(data[area_name], area_name) if area_name in data else None

    if lat.shape != lon.shape or lat.shape not in (C48_SHAPE, C48_VERTEX_SHAPE):
        raise ValueError(f"{path.name} must have matching C48 latitude and longitude dimensions.")
    if (np.any(np.abs(lat) > 90) or np.any(lon < -180) or np.any(lon > 360)):
        raise ValueError(f"{path.name} must give coordinates in degrees north and degrees east.")
    if area is not None and (area.shape != C48_SHAPE or np.any(area <= 0)):
        raise ValueError(f"{path.name} must have positive C48 cell areas when {area_name} is supplied.")

    method = "Supplied cell vertices"
    if lat.shape == C48_SHAPE:
        lat, lon = _vertices_from_centres(lat, lon)
        method = "Cell vertices estimated from supplied centres"
    return {"lat": lat, "lon": (lon + 180) % 360 - 180, "cs_area": area, "method": method}


def _finite_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers.")
    return array.astype(np.float64, copy=False)


def _vertices_from_centres(lat, lon):
    # Estimate vertices face by face in 3D to avoid averaging across a longitude seam.
    lat, lon = np.deg2rad(lat), np.deg2rad(lon)
    centres = np.stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
    padded = np.pad(centres, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    padded[:, 0] = 2 * padded[:, 1] - padded[:, 2]
    padded[:, -1] = 2 * padded[:, -2] - padded[:, -3]
    padded[:, :, 0] = 2 * padded[:, :, 1] - padded[:, :, 2]
    padded[:, :, -1] = 2 * padded[:, :, -2] - padded[:, :, -3]
    vertices = padded[:, :-1, :-1] + padded[:, 1:, :-1] + padded[:, :-1, 1:] + padded[:, 1:, 1:]
    x, y, z = np.moveaxis(vertices, -1, 0)
    return np.rad2deg(np.arctan2(z, np.hypot(x, y))), np.rad2deg(np.arctan2(y, x))


def run_composition(mission, annual_nox_kg, case_path, baseline_path, grid_path, output_dir):
    """Check the named inputs and write the Set 2 outputs when available."""
    scale = nox_scale(annual_nox_kg)
    paths = {label: Path(path) if path is not None else None for label, path in
             (("case", case_path), ("baseline", baseline_path), ("grid", grid_path))}
    report = {
        "route": mission["route"],
        "dataset_code_per_v3": mission["dataset_code_per_v3"],
        "status": "Awaiting composition inputs",
        "annual_nox_kg_no2_basis": annual_nox_kg,
        "reference_nox_kg_no2_basis": REFERENCE_NOX_KG_NO2_BASIS,
        "nox_scale": scale,
        "input_files": {label: str(path) if path is not None else None for label, path in paths.items()},
        "issues": [],
        "outputs": [],
    }
    inputs = {}
    for label, reader in (("case", read_response), ("baseline", read_response), ("grid", read_c48_grid)):
        path = paths[label]
        if path is None:
            report["issues"].append(f"Choose the confirmed {label} file.")
        elif not path.is_file():
            report["issues"].append(f"{label.capitalize()} file was not found at {path}.")
        else:
            try:
                inputs[label] = reader(path)
            except (BadZipFile, EOFError, OSError, ValueError) as error:
                report["issues"].append(f"{label.capitalize()} input — {error}")

    if "case" not in inputs or "baseline" not in inputs:
        return report
    if paths["case"].samefile(paths["baseline"]):
        report["issues"].append("Choose separate case and baseline simulations.")
        return report
    try:
        response = calculate_response(inputs["case"], inputs["baseline"], annual_nox_kg)
    except ValueError as error:
        report["issues"].append(str(error))
        return report

    report["global_ozone_change_tg"] = response.global_ozone_change_tg
    report["status"] = "Global ozone calculated, maps pending"
    grid = inputs.get("grid")
    if grid is None:
        return report
    if grid["cs_area"] is not None and not np.allclose(
            grid["cs_area"], response.cell_area_m2, rtol=1e-6, atol=0):
        report["issues"].append("Grid cell areas do not match those in the response archives.")
        return report

    report.update(status="Complete", grid_geometry=grid["method"],
                  outputs=["composition.json", "surface_changes.npz", "Ozone.png", "PM.png"])
    _write_outputs(Path(output_dir), response, grid, report)
    return report


def _write_outputs(directory, response, grid, report):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        files = Path(temporary)
        plot_c48_change(files / "Ozone.png", grid, response.surface_ozone_change_pptv,
                      report["route"], "surface ozone change", "pptv")
        plot_c48_change(files / "PM.png", grid, response.surface_pm25_change_ng_m3,
                      report["route"], "surface PM₂.₅ change", "ng/m³")
        np.savez_compressed(files / "surface_changes.npz",
                            ozone_change_pptv=response.surface_ozone_change_pptv,
                            pm25_change_ng_m3=response.surface_pm25_change_ng_m3,
                            cs_area=response.cell_area_m2)
        with (files / "composition.json").open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        for name in report["outputs"]:
            (files / name).replace(directory / name)


def plot_c48_change(path, grid, values, route, quantity, unit):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from map_basemap import natural_earth_land

    geographic = ccrs.PlateCarree()
    limit = float(np.max(np.abs(values))) or 1.0
    norm = Normalize(vmin=-limit, vmax=limit)
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained",
                           subplot_kw={"projection": ccrs.Robinson()})
    try:
        ax.set_global()
        ax.set_facecolor("#f1f4f7")
        for face_lon, face_lat, face_values in zip(grid["lon"], grid["lat"], values, strict=True):
            mesh = ax.pcolormesh(face_lon, face_lat, face_values, shading="flat",
                                 cmap="RdBu_r", norm=norm, transform=geographic)
        ax.add_feature(natural_earth_land(geographic, facecolor="none", edgecolor="#56636f",
                                         linewidth=0.4), zorder=3)
        ax.gridlines(linewidth=0.3, color="#81909b", linestyle=":", alpha=0.6)
        ax.set_title(f"{route.replace('-', '–')} annual mean {quantity}", loc="left",
                     fontsize=15, pad=11, weight="semibold")
        scale = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.06, pad=0.055,
                             aspect=37)
        scale.set_label(f"Change attributable to route NOₓ ({unit})")
        fig.savefig(path, dpi=200, metadata={"Description": "Cartopy map with Natural Earth basemap"})
    finally:
        plt.close(fig)


def ozone_column_du_from_vv(mixing_ratio, air_mass_kg, area_m2):
    """Slide 18 raw-output example, with time then layer then horizontal axes."""
    vv = np.asarray(mixing_ratio, dtype=np.float64)
    air = np.asarray(air_mass_kg, dtype=np.float64)
    area = np.asarray(area_m2, dtype=np.float64)
    if vv.shape != air.shape or vv.ndim != area.ndim + 2 or vv.shape[2:] != area.shape:
        raise ValueError("Expected matching time-by-layer fields on the supplied area grid.")
    if np.any(area <= 0) or np.any(air < 0):
        raise ValueError("Cell areas must be positive and air masses non-negative.")
    ozone_mol = vv * (air / 0.02897)  # kg of air divided by kg/mol
    return ozone_mol.sum(axis=1) / area / 4.4615e-4
