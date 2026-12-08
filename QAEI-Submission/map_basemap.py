"""Natural Earth land polygons bundled for offline Cartopy maps."""

from pathlib import Path


def natural_earth_land(geographic, **style):
    from cartopy.feature import ShapelyFeature
    from cartopy.io.shapereader import Reader

    reader = Reader(Path(__file__).with_name("basemap") / "ne_110m_land.shp")
    try:
        return ShapelyFeature(tuple(reader.geometries()), geographic, **style)
    finally:
        reader.close()
