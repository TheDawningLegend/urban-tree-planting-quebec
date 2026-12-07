"""Download the OpenStreetMap areas that tell bare soil from gravel into data/osm/.

Usage: python src/download/osm.py

The land cover puts gravel, bare soil and rock in one "mineral surface" class.
Most of it is gravel (parking lots, rail yards, infields), so it is labelled
not plantable, except inside OpenStreetMap soil areas that are not gravel
areas (see split_minerals in dataset/prepare_dataset.py). Writes, in WGS 84:
    soil.geojson    farmland, meadow, grass, park, garden, allotments, orchard, vacant lots
    gravel.geojson  parking, pitch, industrial, railway, quarry, construction
Files already on disk are skipped; delete them to download the current areas.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import requests
from shapely.geometry import MultiPolygon, Polygon, mapping
from shapely.ops import unary_union

from common import DATA_DIR
from download.imagery import city_boundary

OSM_DIR = DATA_DIR / "osm"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
# Overpass refuses requests' default user agent (HTTP 406).
HEADERS = {"User-Agent": "urban-tree-planting-quebec/1.0"}
AREAS = {
    "soil": ['landuse~"^(farmland|meadow|grass|allotments|orchard|greenfield|brownfield)$"',
             'leisure~"^(park|garden)$"'],
    "gravel": ['amenity="parking"', 'leisure="pitch"',
               'landuse~"^(industrial|railway|quarry|construction)$"'],
}


def query(filters, bbox):
    """Overpass query for the closed ways and multipolygons matching any of `filters`."""
    south, west, north, east = bbox
    parts = "".join(f"way[{f}]({south},{west},{north},{east});"
                    f"relation[{f}][type=multipolygon]({south},{west},{north},{east});"
                    for f in filters)
    return f"[out:json][timeout:300];({parts});out geom;"


def polygons(element):
    """Shapely polygons of an Overpass way or multipolygon relation (`out geom`)."""
    def ring(geometry):
        return [(p["lon"], p["lat"]) for p in geometry]
    if element["type"] == "way":
        points = ring(element.get("geometry", []))
        return [Polygon(points)] if len(points) >= 4 and points[0] == points[-1] else []
    outers = [ring(m["geometry"]) for m in element.get("members", [])
              if m["type"] == "way" and m.get("role") == "outer" and "geometry" in m]
    inners = [ring(m["geometry"]) for m in element.get("members", [])
              if m["type"] == "way" and m.get("role") == "inner" and "geometry" in m]
    shapes = [Polygon(o) for o in outers if len(o) >= 4 and o[0] == o[-1]]
    holes = [Polygon(i) for i in inners if len(i) >= 4 and i[0] == i[-1]]
    if not shapes:
        return []
    area = unary_union([s.buffer(0) for s in shapes])
    if holes:
        area = area.difference(unary_union([h.buffer(0) for h in holes]))
    return [area]


def download_osm(dest=OSM_DIR):
    dest.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    west, south, east, north = city_boundary(session).bounds
    for name, filters in AREAS.items():
        path = dest / f"{name}.geojson"
        if path.exists():
            print(f"{path.name}: already downloaded, skipping")
            continue
        print(f"{path.name}: querying Overpass")
        response = session.post(OVERPASS_URL, data={"data": query(filters, (south, west, north, east))},
                                headers=HEADERS, timeout=600)
        response.raise_for_status()
        shapes = [p.buffer(0) for e in response.json()["elements"] for p in polygons(e)]
        area = unary_union([s for s in shapes if not s.is_empty])
        if isinstance(area, Polygon):
            area = MultiPolygon([area])
        feature = {"type": "Feature", "properties": {}, "geometry": mapping(area)}
        tmp = path.with_name(path.name + ".part")
        tmp.write_text(json.dumps(feature), encoding="utf-8")
        tmp.replace(path)
        print(f"{path.name}: {len(shapes)} areas")


if __name__ == "__main__":
    download_osm()
