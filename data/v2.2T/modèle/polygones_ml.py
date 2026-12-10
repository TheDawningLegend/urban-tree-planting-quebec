"""Former des zones sur les contours prédits, puis les partager entre capteurs."""

import argparse
import csv
import gzip
import json
import math
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely import STRtree, intersection, make_valid, set_precision, union_all
from shapely.geometry import MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import transform

from routes import ORIGIN_LAT, ORIGIN_LON, X_METRES, Y_METRES, metric_xy
from zones import LABELS, _clip_ring


ROOT = Path(__file__).resolve().parents[3]
MODEL = Path(__file__).resolve().parent
INPUTS = ROOT / "data" / "pm25"
DEFAULT_AREAS = ROOT / "figures" / "quebec_polygones_ml_v2.geojson.gz"
USES = {"residentiel", "industriel", "autre"}
CLASSES = ("eau", "industriel", "residentiel", "autre")
DISPLAY_LABELS = {**LABELS, "autre": "Zone commerciale / touristique"}
GEOMETRY_PRECISION_M = 0.25
SIMPLIFY_M = 2


def polygonal(geometry):
    if geometry.geom_type in {"Polygon", "MultiPolygon"}:
        return geometry
    if geometry.geom_type != "GeometryCollection":
        return MultiPolygon()
    parts = [polygonal(part) for part in geometry.geoms if not part.is_empty]
    return union_all(parts) if parts else MultiPolygon()


def prepare_geometry(geometry):
    return set_precision(polygonal(make_valid(geometry)), GEOMETRY_PRECISION_M)


def local_projection(x, y, z=None):
    return [(lon - ORIGIN_LON) * X_METRES for lon in x], [(lat - ORIGIN_LAT) * Y_METRES for lat in y]


def wgs84_projection(x, y, z=None):
    return [point / X_METRES + ORIGIN_LON for point in x], [point / Y_METRES + ORIGIN_LAT for point in y]


def coordinates_rounded(value):
    if isinstance(value, (list, tuple)):
        return [coordinates_rounded(item) for item in value]
    return round(value, 6)


def geojson_geometry(geometry):
    return geojson_wgs84(transform(wgs84_projection, geometry))


def geojson_wgs84(geometry):
    valid = set_precision(polygonal(make_valid(geometry)), 0.000001)
    data = mapping(valid)
    data["coordinates"] = coordinates_rounded(data["coordinates"])
    return data


def read_features(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))["features"]


def read_predictions(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        return {int(row["row_index"]): (row["class"], float(row["confidence"]) if row["confidence"] else None)
                for row in csv.DictReader(stream)}


def read_parcel_shapes(archive_path, predicted):
    import shapefile
    from pyproj import CRS, Transformer

    with zipfile.ZipFile(archive_path) as archive:
        projection_file = next(name for name in archive.namelist() if name.lower().endswith(".prj"))
        crs = CRS.from_wkt(archive.read(projection_file).decode("ascii"))
    to_metres = Transformer.from_crs(4326, crs, always_xy=True).transform
    to_wgs84 = Transformer.from_crs(crs, 4326, always_xy=True).transform
    parcels, classes, confidence = [], [], []
    with shapefile.Reader(str(archive_path)) as reader:
        for record in reader.iterShapes():
            row_id = record.oid
            if row_id not in predicted or not record.points:
                continue
            kind, score = predicted[row_id]
            if kind not in CLASSES or (score is not None and not 0 <= score <= 1):
                raise ValueError(f"Prédiction d’usage invalide pour le polygone {row_id}.")
            geometry = prepare_geometry(shape(record.__geo_interface__))
            if not geometry.is_empty and geometry.area > 0:
                parcels.append(geometry)
                classes.append(kind)
                confidence.append(score)
    if not parcels:
        raise ValueError("Aucun polygone prédictif dans la source municipale.")
    return parcels, classes, confidence, to_metres, to_wgs84


def official_districts(source, to_metres):
    boroughs = read_features(source / "_arrondissements_source.geojson")
    city = union_all([prepare_geometry(transform(to_metres, shape(feature["geometry"]))) for feature in boroughs])
    neighborhoods = sorted(read_features(source / "_quartiers_source.geojson"), key=lambda feature: int(feature["properties"]["ID"]))
    remaining = city
    for feature in neighborhoods:
        properties = feature["properties"]
        district = prepare_geometry(transform(to_metres, shape(feature["geometry"])))
        inside = polygonal(remaining.intersection(district))
        if not inside.is_empty:
            yield int(properties["ID"]), properties["NOM"], inside
            remaining = polygonal(remaining.difference(inside))
    if not remaining.is_empty:
        yield 0, "Hors quartier numéroté", remaining


def write_gzip(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_bytes(gzip.compress(payload, mtime=0))
        temporary.replace(path)


def prepare_polygons(source, predictions, output):
    parcels, classes, confidence, to_metres, to_wgs84 = read_parcel_shapes(source / "_usages_source.zip", read_predictions(predictions))
    spatial_index = STRtree(parcels)
    features = []
    for district, name, neighborhood in official_districts(source, to_metres):
        indices = spatial_index.query(neighborhood, predicate="intersects")
        groups = defaultdict(list)
        for index in indices:
            groups[classes[index]].append(index)
        remaining = neighborhood
        areas = []
        for kind in CLASSES:
            group = groups[kind]
            if not group:
                continue
            pieces = intersection([parcels[index] for index in group], neighborhood)
            dissolved = prepare_geometry(polygonal(union_all(pieces)).simplify(SIMPLIFY_M, preserve_topology=True))
            area = polygonal(remaining.intersection(dissolved))
            if area.is_empty or not area.area:
                continue
            weighted = [(piece.area, confidence[index]) for piece, index in zip(pieces, group)
                        if confidence[index] is not None]
            mass = sum(weight for weight, _ in weighted)
            score = round(sum(weight * vote for weight, vote in weighted) / mass, 3) if mass else None
            areas.append((kind, area, len(group), score))
            remaining = polygonal(remaining.difference(area))
        if not remaining.is_empty and remaining.area:
            areas.append(("inconnu", remaining, 0, None))
        for kind, area, count, confidence_score in areas:
            geometry = geojson_wgs84(transform(to_wgs84, area))
            if not geometry["coordinates"]:
                continue
            features.append({"type": "Feature", "geometry": geometry, "properties": {
                "kind": kind, "district": district, "district_name": name,
                "parcel_count": count, "land_confidence": confidence_score,
            }})
        print(f"{name} · {len(indices):,} polygones sources · {len(areas)} usages", flush=True)
    write_gzip(output, {"type": "FeatureCollection", "features": features, "parcels": len(parcels),
                        "precision_metres": GEOMETRY_PRECISION_M, "simplification_metres": SIMPLIFY_M})
    print(f"{output} · {len(features)} grandes zones", flush=True)


class PolygonTerrain:
    def __init__(self, features):
        self.regions = []
        for feature in features:
            geometry = polygonal(make_valid(transform(local_projection, shape(feature["geometry"]))))
            if not geometry.is_empty:
                self.regions.append((feature["properties"], geometry))
        self.index = STRtree([geometry for _, geometry in self.regions])

    def classify(self, lon, lat):
        point = Point(metric_xy(lon, lat))
        for index in sorted(self.index.query(point, predicate="covered_by")):
            properties, _ = self.regions[index]
            return properties
        return {"kind": "inconnu", "district": 0, "district_name": "Hors quartier numéroté"}


def load_terrain(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return PolygonTerrain(json.load(stream)["features"])


def voronoi_in(geometry, donors):
    if len(donors) == 1:
        yield donors[0], geometry
        return

    west, south, east, north = geometry.bounds
    bounds = [(west, south), (east, south), (east, north), (west, north)]
    for donor in donors:
        x, y = donor["xy"]
        ring = bounds
        for peer in donors:
            peer_x, peer_y = peer["xy"]
            dx, dy = peer_x - x, peer_y - y
            norm = math.hypot(dx, dy)
            if not norm:
                continue
            ring = _clip_ring(ring, (dx / norm, dy / norm,
                                     (dx * (peer_x + x) + dy * (peer_y + y)) / (2 * norm)))
            if len(ring) < 3:
                break
        if len(ring) >= 3:
            piece = polygonal(geometry.intersection(Polygon(ring)))
            if not piece.is_empty and piece.area > 0:
                yield donor, piece


def feature(geometry, properties):
    return {"type": "Feature", "geometry": geojson_geometry(geometry), "properties": properties}


def collection(features):
    return {"type": "FeatureCollection", "features": features}


def build_zones(terrain, stations):
    eligible = defaultdict(list)
    for station in stations:
        kind = station["land_use"]
        if kind in USES and station.get("road_id") is None and station["pm25"] is not None:
            eligible[kind].append({"id": station["station_id"], "district": station["district"],
                                   "xy": metric_xy(station["lon"], station["lat"]), "pm25": station["pm25"]})

    summaries, large_zones, subzones = [], [], []
    for area, geometry in terrain.regions:
        kind, district = area["kind"], area["district"]
        zone_id = f"{kind}:{district}"
        label = f"{DISPLAY_LABELS[kind]} {district}" if district else DISPLAY_LABELS[kind]
        same_kind = eligible[kind]
        local = [donor for donor in same_kind if donor["district"] == district]
        values = [donor["pm25"] for donor in local]
        if local:
            support = "local"
        elif same_kind:
            support = "extrapolation_hors_zone"
        else:
            support = "aucun_capteur_compatible" if kind in USES else "usage_non_estime"
        selected = sorted(local or same_kind, key=lambda donor: str(donor["id"]), reverse=True)
        donors = list({donor["xy"]: donor for donor in selected}.values())
        properties = {
            **area, "zone_id": zone_id, "zone_name": label, "land_use": kind,
            "station_count": len(local), "local_station_ids": [donor["id"] for donor in local],
            "mean": statistics.fmean(values) if values else None, "median": statistics.median(values) if values else None,
            "area_m2": round(geometry.area), "support": support,
        }
        large_zones.append(feature(geometry, properties))
        pieces = list(voronoi_in(geometry, donors)) if donors else [(None, geometry)]
        summaries.append({"id": zone_id, "label": label, "station_ids": properties["local_station_ids"],
                          "subzone_count": sum(donor is not None for donor, _ in pieces), **properties})
        for donor, part in pieces:
            info = {**properties, "subzone_name": label, "area_m2": round(part.area)}
            if donor:
                reference = donor["id"]
                point = part.representative_point()
                info.update({"subzone_id": f"{zone_id}:{reference}", "subzone_name": f"{label} – capteur {reference}",
                             "station_id": reference, "pm25": donor["pm25"],
                             "distance_m": round(math.dist(donor["xy"], (point.x, point.y)))})
            subzones.append(feature(part, info))
    return {"zones": summaries, "large_zones": collection(large_zones), "subzones": collection(subzones)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=INPUTS)
    parser.add_argument("--predictions", type=Path, default=MODEL / "predictions_usages.csv.gz")
    parser.add_argument("--sortie", type=Path, default=DEFAULT_AREAS)
    args = parser.parse_args()
    prepare_polygons(args.sources, args.predictions, args.sortie)


if __name__ == "__main__":
    main()
