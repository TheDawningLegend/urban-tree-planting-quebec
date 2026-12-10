"""Échantillonner les usages municipaux et découper les tuiles à la frontière."""

import argparse
import base64
import gzip
import json
import math
import warnings
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import shapefile
from pyproj import CRS, Transformer
from shapely import STRtree, contains_xy, make_valid, points, prepare, union_all
from shapely.geometry import box, mapping, shape


ROOT = Path(__file__).resolve().parents[3]
ORIGIN = (-71.245, 46.825)
Y_METRES = 111195.08
X_METRES = Y_METRES * math.cos(math.radians(ORIGIN[1]))
STEP = 20
TILE = 200
SAMPLES = TILE // STEP
SOURCES = {
    "usages": {
        "name": "Ville de Québec · Utilisation du sol",
        "url": "https://www.donneesquebec.ca/recherche/dataset/vque_54",
        "license": "CC BY 4.0",
    },
    "quartiers": {
        "name": "Ville de Québec · Quartiers",
        "url": "https://www.donneesquebec.ca/recherche/dataset/vque_9",
        "license": "CC BY 4.0",
    },
    "limites": {
        "name": "Ville de Québec · Arrondissements",
        "url": "https://www.donneesquebec.ca/recherche/dataset/5ddf584d-b73d-4cd7-b203-28c3b5364d66",
        "license": "CC BY 4.0",
    },
}


def features(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))["features"]


def polygon_parts(geometry):
    if geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from polygon_parts(part)


def parcels(path):
    with zipfile.ZipFile(path) as archive:
        projection_file = next(name for name in archive.namelist() if name.endswith(".prj"))
        crs = CRS.from_wkt(archive.read(projection_file).decode("ascii"))

    shapes, codes, descriptions, sizes = [], [], {"": "Usage non inventorié"}, []
    with shapefile.Reader(str(path)) as reader, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for row in reader.iterShapeRecords(fields=["CODE_USAGE", "DESCRIPTIO", "SUPERFICIE"]):
            if not row.shape.points:
                continue
            code = row.record["CODE_USAGE"]
            geometry = shape(row.shape.__geo_interface__)
            if geometry.is_empty:
                continue
            descriptions[code] = row.record["DESCRIPTIO"]
            shapes.append(geometry)
            codes.append(code)
            sizes.append(row.record["SUPERFICIE"] or geometry.area)
    print(f"{len(shapes):,} polygones d’usage chargés.", flush=True)
    lookup = {code: index for index, code in enumerate(sorted(descriptions))}
    catalogue = [[code, descriptions[code]] for code in lookup]
    return (Transformer.from_crs(4326, crs, always_xy=True), STRtree(shapes),
            np.array([lookup[code] for code in codes], dtype=np.uint8), np.asarray(sizes), catalogue)


def usage_grid(city, districts, usage_file, bounds):
    x0, y0, x1, y1 = bounds
    usage = np.full((y1-y0, x1-x0), 255, dtype=np.uint8)
    district_ids = np.zeros_like(usage)
    transformer, parcel_tree, codes, sizes, catalogue = parcels(usage_file)
    district_tree = STRtree([make_valid(shape(feature["geometry"])) for feature in districts])
    official_ids = np.array([int(feature["properties"]["ID"]) for feature in districts], dtype=np.uint8)
    lon_samples = ORIGIN[0] + (np.arange(x0, x1) + 0.5) * STEP / X_METRES
    for first in range(y0, y1, 40):
        last = min(first + 40, y1)
        lat_samples = ORIGIN[1] + (np.arange(first, last) + 0.5) * STEP / Y_METRES
        lon, lat = np.meshgrid(lon_samples, lat_samples)
        city_indices = np.flatnonzero(contains_xy(city, lon, lat))
        local_usage = np.zeros(len(city_indices), dtype=np.uint8)
        local_districts = np.zeros_like(local_usage)
        city_lon, city_lat = lon.flat[city_indices], lat.flat[city_indices]
        x, y = transformer.transform(city_lon, city_lat)
        point_ids, parcel_ids = parcel_tree.query(points(x, y), predicate="intersects")
        if len(point_ids):
            order = np.lexsort((parcel_ids, sizes[parcel_ids], point_ids))
            _, unique = np.unique(point_ids[order], return_index=True)
            best = order[unique]
            local_usage[point_ids[best]] = codes[parcel_ids[best]]
        point_ids, feature_ids = district_tree.query(points(city_lon, city_lat), predicate="intersects")
        local_districts[point_ids] = official_ids[feature_ids]
        usage[first-y0:last-y0, :].flat[city_indices] = local_usage
        district_ids[first-y0:last-y0, :].flat[city_indices] = local_districts
    by_code = Counter(usage[usage != 255].ravel())
    print(f"{sum(by_code.values()):,} points dans la ville.", flush=True)
    return usage, district_ids, catalogue


def boundary_tiles(city, bounds):
    x0, y0, x1, y1 = bounds
    edges = {}
    prepare(city)
    for row in range(y0 // SAMPLES, y1 // SAMPLES):
        south = ORIGIN[1] + row * TILE / Y_METRES
        north = ORIGIN[1] + (row + 1) * TILE / Y_METRES
        for col in range(x0 // SAMPLES, x1 // SAMPLES):
            west = ORIGIN[0] + col * TILE / X_METRES
            east = ORIGIN[0] + (col + 1) * TILE / X_METRES
            cell = box(west, south, east, north)
            if city.covers(cell) or not city.intersects(cell):
                continue
            parts = list(polygon_parts(city.intersection(cell)))
            if parts:
                edges[f"{col}:{row}"] = [mapping(part)["coordinates"] for part in parts]
    return edges


def prepare_asset(source, output):
    boroughs = features(source / "_arrondissements_source.geojson")
    districts = features(source / "_quartiers_source.geojson")
    city = union_all([make_valid(shape(feature["geometry"])) for feature in boroughs])
    west, south, east, north = city.bounds
    bounds = (math.floor((west-ORIGIN[0])*X_METRES/TILE) * SAMPLES,
              math.floor((south-ORIGIN[1])*Y_METRES/TILE) * SAMPLES,
              math.ceil((east-ORIGIN[0])*X_METRES/TILE) * SAMPLES,
              math.ceil((north-ORIGIN[1])*Y_METRES/TILE) * SAMPLES)
    prepare(city)
    usage, district_ids, catalogue = usage_grid(city, districts, source / "_usages_source.zip", bounds)
    edges = boundary_tiles(city, bounds)
    metadata = {
        "origin": ORIGIN, "metres_lon": X_METRES, "metres_lat": Y_METRES,
        "bounds": bounds, "step_m": STEP, "tile_m": TILE, "catalogue": catalogue,
        "districts": {int(feature["properties"]["ID"]): feature["properties"]["NOM"] for feature in districts},
        "sources": SOURCES, "edges": edges,
        "usage": base64.b64encode(usage.tobytes()).decode("ascii"),
        "district_ids": base64.b64encode(district_ids.tobytes()).decode("ascii"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    output.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f"{output} · {output.stat().st_size:,} octets · {len(edges)} bords découpés", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "data" / "pm25")
    parser.add_argument("--sortie", type=Path, default=ROOT / "figures" / "quebec_usages_v2.json.gz")
    options = parser.parse_args()
    prepare_asset(options.sources, options.sortie)


if __name__ == "__main__":
    main()
