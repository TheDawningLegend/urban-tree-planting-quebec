"""Read the municipal boundary, land-use mask and road axes for Québec City."""

import base64
import gzip
import json
import math
import re
import statistics
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path


def _extent(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


class _Ring:
    BIN = 0.002

    def __init__(self, vertices):
        self.bounds = _extent(vertices)
        self.edges = defaultdict(list)
        for a, b in zip(vertices, vertices[1:] + vertices[:1]):
            first = math.floor(min(a[1], b[1]) / self.BIN)
            last = math.floor(max(a[1], b[1]) / self.BIN)
            for index in range(first, last + 1):
                self.edges[index].append((a, b))

    def covers(self, lon, lat):
        west, south, east, north = self.bounds
        if not west <= lon <= east or not south <= lat <= north:
            return False
        inside = False
        for (ax, ay), (bx, by) in self.edges.get(math.floor(lat / self.BIN), ()):
            if min(ax, bx) <= lon <= max(ax, bx) and min(ay, by) <= lat <= max(ay, by):
                cross = (bx - ax) * (lat - ay) - (by - ay) * (lon - ax)
                if abs(cross) < 1e-14:
                    return True
            if (ay > lat) != (by > lat) and lon < ax + (bx - ax) * (lat - ay) / (by - ay):
                inside = not inside
        return inside


def _normalize(name):
    unaccented = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", unaccented.lower()))


def _line_distance(lon, lat, line, metres_lon, metres_lat):
    def xy(point):
        return (point[0] - lon) * metres_lon, (point[1] - lat) * metres_lat

    coordinates = [xy(point) for point in line]
    best = math.inf
    for (ax, ay), (bx, by) in zip(coordinates, coordinates[1:]):
        dx, dy = bx - ax, by - ay
        length_squared = dx * dx + dy * dy
        scale = max(0, min(1, -(ax * dx + ay * dy) / length_squared)) if length_squared else 0
        best = min(best, math.hypot(ax + scale * dx, ay + scale * dy))
    return best


class CitySpatialData:
    def __init__(self, data):
        features = data["features"]
        self.boundary, = (row["geometry"] for row in features if row["properties"]["layer"] == "boundary")
        self.sources = data["sources"]
        polygons = (self.boundary["coordinates"] if self.boundary["type"] == "MultiPolygon"
                    else [self.boundary["coordinates"]])
        self.polygons = [[_Ring(ring) for ring in polygon] for polygon in polygons]
        self.bounds = _extent([point for polygon in polygons for point in polygon[0]])
        self.mask_meta = data["residential_mask"]
        self.mask = zlib.decompress(base64.b64decode(self.mask_meta["packed"], validate=True))
        self.roads = {row["properties"]["road_id"]: row for row in features
                      if row["properties"]["layer"] == "road"}
        self._road_segments = []
        for road in self.roads.values():
            prop = road["properties"]
            road_id, name = prop["road_id"], prop["road_name"]
            primary = set(prop["major_segments"])
            words = _normalize(name).split(maxsplit=1)
            specific = words[1] if len(words) == 2 else words[0]
            for i, segment in enumerate(road["geometry"]["coordinates"]):
                self._road_segments.append((_extent(segment), road_id, name, specific, i in primary, segment))

    def contains(self, lon, lat):
        return any(exterior.covers(lon, lat) and not any(hole.covers(lon, lat) for hole in holes)
                   for exterior, *holes in self.polygons)

    def is_residential(self, lon, lat):
        meta = self.mask_meta
        ix = math.floor((lon - meta["lon0"]) * meta["x_metres"] / meta["step_m"]) - meta["x0"]
        iy = math.floor((lat - meta["lat0"]) * meta["y_metres"] / meta["step_m"]) - meta["y0"]
        if not (0 <= ix < meta["width"] and 0 <= iy < meta["height"]):
            return False
        idx = iy * meta["width"] + ix
        return bool(self.mask[idx // 8] & (128 >> (idx % 8)))

    def road_for(self, station):
        lon, lat = station["lon"], station["lat"]
        x_metres = self.mask_meta["x_metres"]
        y_metres = self.mask_meta["y_metres"]
        name = " " + _normalize(station["name"]) + " "
        x_pad, y_pad = 80 / x_metres, 80 / y_metres
        matches = []
        for (west, south, east, north), road_id, road_name, specific, major, segment in self._road_segments:
            if not west - x_pad <= lon <= east + x_pad or not south - y_pad <= lat <= north + y_pad:
                continue
            named = len(specific) >= 5 and f" {specific} " in name
            if not (named or major):
                continue
            distance = _line_distance(lon, lat, segment, x_metres, y_metres)
            if distance <= (80 if named else 45):
                matches.append((not named, distance, road_id, road_name))
        if not matches:
            return {"road_id": None}
        by_proximity, distance, road_id, road_name = min(matches)
        return {"road_id": road_id, "road_name": road_name, "road_distance_m": round(distance, 1),
                "road_association": "proximité d’un axe classé" if by_proximity else "nom concordant"}


def load_spatial(path):
    path = Path(path)
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt", encoding="utf-8-sig") as stream:
        return CitySpatialData(json.load(stream))


def classify_stations(stations, spatial):
    classified = []
    for station in stations:
        access = spatial.road_for(station)
        residential = spatial.is_residential(station["lon"], station["lat"])
        context = "routier présumé" if access["road_id"] is not None else "résidentiel" if residential else "autre"
        classified.append({**station, **access, "context": context})
    return classified


def road_layer(stations, spatial, value_key="pm25"):
    references = defaultdict(list)
    for station in stations:
        road_id = station.get("road_id")
        if road_id is not None and station.get(value_key) is not None:
            references[road_id].append(station)
    features = []
    for road_id, group in sorted(references.items()):
        source = spatial.roads[road_id]
        coords = source["geometry"]["coordinates"]
        length = sum(math.hypot((b[0] - a[0]) * spatial.mask_meta["x_metres"],
                                (b[1] - a[1]) * spatial.mask_meta["y_metres"])
                     for line in coords for a, b in zip(line, line[1:]))
        features.append({**source, "properties": {
            "road_id": road_id, "road_name": source["properties"]["road_name"],
            "pm25": statistics.median(station[value_key] for station in group),
            "station_ids": [station["station_id"] for station in group],
            "station_distances_m": [station["road_distance_m"] for station in group],
            "traced_length_m": round(length),
        }})
    return {"type": "FeatureCollection", "features": features}
