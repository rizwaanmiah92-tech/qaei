"""Distribute annual cruise fuel along a great circle on the coursework grid."""

import csv
from dataclasses import dataclass
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


LATITUDE_EDGES = np.arange(-90, 91)
LONGITUDE_EDGES = np.arange(-180, 181)
ALTITUDE_STEP_M = 100


def regular_global_cell_areas_m2(latitude_centres_deg, longitude_centres_deg):
    """Areas of the 1-degree global grid on a sphere of radius 6371 km."""
    lat = np.asarray(latitude_centres_deg)
    lon = np.asarray(longitude_centres_deg)
    if (lat.shape != (180,) or lon.shape != (360,)
            or not np.allclose(lat, LATITUDE_EDGES[:-1] + 0.5)
            or not np.allclose(lon, LONGITUDE_EDGES[:-1] + 0.5)):
        raise ValueError("Expected ascending 1-degree global cell centres.")
    latitude_band = np.sin(np.deg2rad(lat + 0.5)) - np.sin(np.deg2rad(lat - 0.5))
    return 6_371_000.0 ** 2 * np.deg2rad(1) * latitude_band[:, None] * np.ones((1, 360))


CELL_AREA_KM2 = regular_global_cell_areas_m2(
    LATITUDE_EDGES[:-1] + 0.5, LONGITUDE_EDGES[:-1] + 0.5
) / 1e6


@dataclass(frozen=True)
class CruiseFuelGrid:
    """Store the occupied altitude layer as arrays indexed by latitude, longitude."""

    altitude_lower_m: int
    one_way_distance_km: np.ndarray
    annual_fuel_kg: np.ndarray

    @property
    def altitude_upper_m(self):
        return self.altitude_lower_m + ALTITUDE_STEP_M

    @property
    def annual_fuel_kg_km2(self):
        return self.annual_fuel_kg / CELL_AREA_KM2


def calc_waypoints(start, end, n, *, midpoints=False):
    """T2 slide 4. Return n great-circle latitude/longitude pairs in degrees.

    By default include the endpoints. Fuel gridding samples segment centres.
    """
    if not isinstance(n, (int, np.integer)) or n < (1 if midpoints else 2):
        raise ValueError("Supply enough points for the requested sampling.")
    # The start vector and its tangent span the plane of the great circle.
    lat, lon = np.deg2rad([start, end]).T
    start, end = np.column_stack((np.cos(lat) * np.cos(lon),
                                 np.cos(lat) * np.sin(lon), np.sin(lat)))
    normal = np.cross(start, end)
    normal_length = np.linalg.norm(normal)
    if normal_length < 1e-12:
        raise ValueError("The route endpoints must determine a unique great-circle segment.")
    angle = math.atan2(normal_length, np.dot(start, end))
    tangent = np.cross(normal / normal_length, start)
    if midpoints:
        angles = angle * (np.arange(n) + 0.5) / n
    else:
        angles = np.linspace(0, angle, n)
    x, y, z = (np.cos(angles)[:, None] * start
               + np.sin(angles)[:, None] * tangent).T
    lat = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    lon = (np.rad2deg(np.arctan2(y, x)) + 180) % 360 - 180

    return np.column_stack((lat, lon))


def grid_cruise_fuel(mission, annual_fuel_kg, altitude_m, *, max_segment_m=250):
    """Assign equal-length great-circle segments to the cells containing their midpoints."""
    distance_km = mission["one_way_distance_km"]
    if not math.isfinite(distance_km) or distance_km <= 0:
        raise ValueError("The route must have positive finite distance.")
    if not math.isfinite(max_segment_m) or max_segment_m <= 0:
        raise ValueError("The maximum segment length must be positive and finite.")
    if any(not math.isfinite(x) or x < 0 for x in (annual_fuel_kg, altitude_m)):
        raise ValueError("Annual fuel and cruise altitude must be finite and non-negative.")

    segment_count = math.ceil(distance_km * 1000 / max_segment_m)
    lat, lon = calc_waypoints(mission["origin_lat_lon_deg"], mission["destination_lat_lon_deg"],
                              segment_count, midpoints=True).T

    # Cells include their south and west edges. The north pole belongs to the last row.
    latitude_indices = np.minimum(np.searchsorted(LATITUDE_EDGES, lat, side="right") - 1, 179)
    longitude_indices = np.searchsorted(LONGITUDE_EDGES, lon, side="right") - 1
    cell_indices = np.ravel_multi_index((latitude_indices, longitude_indices), CELL_AREA_KM2.shape)
    cell_counts = np.bincount(cell_indices, minlength=CELL_AREA_KM2.size).reshape(CELL_AREA_KM2.shape)
    # With equal segment lengths and constant fuel burn per kilometre, this is also the fuel fraction.
    fraction = cell_counts / segment_count
    altitude_lower_m = math.floor(altitude_m / ALTITUDE_STEP_M) * ALTITUDE_STEP_M
    return CruiseFuelGrid(altitude_lower_m, fraction * distance_km, fraction * annual_fuel_kg)


def write_fuel_grid_outputs(grid, mission, directory):
    """Save the sparse 3D inventory and the vertically summed Cartopy map."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        csv_path = Path(temporary) / "fuel_grid.csv"
        map_path = Path(temporary) / "Fuelburn.png"
        _write_grid_csv(grid, csv_path)
        _plot_fuel_map(grid, mission, map_path)
        csv_path.replace(directory / csv_path.name)
        map_path.replace(directory / map_path.name)


def _write_grid_csv(grid, path):
    density = grid.annual_fuel_kg_km2
    fields = ["lat_south_deg", "lat_north_deg", "lon_west_deg", "lon_east_deg",
              "altitude_lower_m", "altitude_upper_m", "one_way_distance_km",
              "annual_fuel_kg", "cell_area_km2", "annual_fuel_kg_km2"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row, column in np.argwhere(grid.one_way_distance_km > 0):
            writer.writerow([
                LATITUDE_EDGES[row], LATITUDE_EDGES[row + 1],
                LONGITUDE_EDGES[column], LONGITUDE_EDGES[column + 1],
                grid.altitude_lower_m, grid.altitude_upper_m,
                grid.one_way_distance_km[row, column], grid.annual_fuel_kg[row, column],
                CELL_AREA_KM2[row, column], density[row, column],
            ])


def _plot_fuel_map(grid, mission, path):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from map_basemap import natural_earth_land

    geographic = ccrs.PlateCarree()
    land = natural_earth_land(geographic, facecolor="#e4e9ed", edgecolor="#7b8994",
                              linewidth=0.35)

    origin, destination = mission["route"].split("-")
    origin_lat, origin_lon = mission["origin_lat_lon_deg"]
    destination_lat, destination_lon = mission["destination_lat_lon_deg"]
    longitude_change = (destination_lon - origin_lon + 180) % 360 - 180
    centre_lon = (origin_lon + longitude_change / 2 + 180) % 360 - 180
    detail_projection = ccrs.PlateCarree(central_longitude=centre_lon)
    rows, columns = np.nonzero(grid.one_way_distance_km)
    relative_lon = (LONGITUDE_EDGES[columns] + 0.5 - centre_lon + 180) % 360 - 180
    extent = (max(-180, relative_lon.min() - 6), min(180, relative_lon.max() + 6),
              max(-90, LATITUDE_EDGES[rows.min()] - 5),
              min(90, LATITUDE_EDGES[rows.max() + 1] + 5))

    density = grid.annual_fuel_kg_km2
    painted_cells = np.ma.masked_equal(density, 0)
    ticks = MaxNLocator(nbins=6).tick_values(0, float(density.max()) or 1.0)
    fig = plt.figure(figsize=(11.4, 5.4), facecolor="white")
    try:
        panels = fig.add_gridspec(1, 2, left=0.055, right=0.975, bottom=0.24, top=0.79,
                                  width_ratios=(1.46, 1), wspace=0.13)
        world = fig.add_subplot(panels[0], projection=ccrs.Robinson())
        detail = fig.add_subplot(panels[1], projection=detail_projection)
        world.set_global()
        detail.set_extent(extent, crs=detail_projection)
        for ax in (world, detail):
            ax.set_facecolor("#f5f8fa")
            ax.spines["geo"].set_edgecolor("#7b8994")
            ax.add_feature(land)
            mesh = ax.pcolormesh(LONGITUDE_EDGES, LATITUDE_EDGES, painted_cells,
                                 shading="flat", cmap="viridis", vmin=0, vmax=ticks[-1],
                                 transform=geographic, zorder=3)
        world.gridlines(xlocs=np.arange(-180, 181, 60), ylocs=np.arange(-60, 61, 30),
                        linewidth=0.4, color="#a5b0b9", linestyle=":")
        labels = detail.gridlines(draw_labels={"left": "y", "bottom": "x"},
                                  linewidth=0.4, color="#a5b0b9", linestyle=":",
                                  x_inline=False, y_inline=False)
        labels.xlabel_style = labels.ylabel_style = {"size": 8, "color": "#425460"}
        detail.scatter([origin_lon, destination_lon], [origin_lat, destination_lat],
                       s=24, facecolors="white", edgecolors="#213342", linewidths=0.9,
                       transform=geographic, zorder=4)
        for code, lon, lat in ((origin, origin_lon, origin_lat),
                               (destination, destination_lon, destination_lat)):
            east_of_centre = (lon - centre_lon + 180) % 360 - 180 > 0
            label_offset = -5 if east_of_centre else 5
            alignment = "right" if east_of_centre else "left"
            detail.annotate(code, xy=(lon, lat), xytext=(label_offset, -11),
                            textcoords="offset points", ha=alignment, transform=geographic,
                            color="#213342", size=9, weight="bold", zorder=5)

        fig.text(0.055, 0.935, f"{origin}–{destination} annual cruise fuel burn",
                 fontsize=20, weight="semibold", color="#192e40")
        fig.text(0.055, 0.875,
                 f"{mission['aircraft']}  ·  {mission['annual_one_way_flights']} one-way legs  ·  "
                 f"{grid.altitude_lower_m:,}–{grid.altitude_upper_m:,} m grid layer",
                 fontsize=10, color="#445b6c")
        world.set_title("Global distribution", loc="left", fontsize=11, pad=8, color="#192e40")
        detail.set_title("Route detail", loc="left", fontsize=11, pad=8, color="#192e40")
        scale = fig.colorbar(mesh, cax=fig.add_axes([0.245, 0.141, 0.51, 0.032]),
                             orientation="horizontal", ticks=ticks)
        scale.set_label("Annual fuel burned per cell area (kg/km²)", fontsize=10)
        scale.ax.tick_params(labelsize=9)
        fig.text(0.975, 0.034, "Basemap: Natural Earth", fontsize=7.5, ha="right", color="#546975")
        fig.savefig(path, dpi=220)
    finally:
        plt.close(fig)
