"""Modèle géographique par usage officiel et influence du capteur compatible le plus proche."""

import base64
import gzip
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


RESIDENTIAL_CODES = {"RF", "RM", "RH", "RC", "RAS"}
ESTIMATED = {"residentiel", "industriel"}
LABELS = {
    "residentiel": "Zone résidentielle",
    "industriel": "Zone industrielle",
    "autre": "Autres usages",
    "eau": "Plan d’eau",
    "inconnu": "Usage non inventorié",
}


def land_kind(code):
    if code in RESIDENTIAL_CODES:
        return "residentiel"
    if code == "I":
        return "industriel"
    if code == "HY":
        return "eau"
    return "autre" if code else "inconnu"


class Terrain:
    def __init__(self, metadata):
        self.lon_origin, self.lat_origin = metadata["origin"]
        self.metres_lon = metadata["metres_lon"]
        self.metres_lat = metadata["metres_lat"]
        self.x0, self.y0, self.x1, self.y1 = metadata["bounds"]
        self.width = self.x1 - self.x0
        self.height = self.y1 - self.y0
        self.step_m = metadata["step_m"]
        self.tile_m = metadata["tile_m"]
        self.samples = self.tile_m // self.step_m
        self.catalogue = metadata["catalogue"]
        self.kinds = [land_kind(code) for code, _ in self.catalogue]
        self.district_names = {int(key): name for key, name in metadata["districts"].items()}
        self.district_names[0] = "Hors quartier numéroté"
        self.sources = metadata["sources"]
        self.edges = metadata["edges"]
        self.usage = base64.b64decode(metadata["usage"], validate=True)
        self.district_ids = base64.b64decode(metadata["district_ids"], validate=True)
        if len(self.usage) != self.width * self.height or len(self.usage) != len(self.district_ids):
            raise ValueError("Les dimensions du masque d’usage sont incohérentes.")

    def xy(self, lon, lat):
        return (lon-self.lon_origin) * self.metres_lon, (lat-self.lat_origin) * self.metres_lat

    def lonlat(self, x, y):
        return x / self.metres_lon + self.lon_origin, y / self.metres_lat + self.lat_origin

    def classify(self, lon, lat):
        x, y = self.xy(lon, lat)
        col = math.floor(x / self.step_m) - self.x0
        row = math.floor(y / self.step_m) - self.y0
        if 0 <= col < self.width and 0 <= row < self.height:
            offset = row * self.width + col
            index = self.usage[offset]
            if index != 255:
                return self._context(index, self.district_ids[offset])
        return self._context(0, 0)

    def _context(self, index, district):
        code, usage = self.catalogue[index]
        return {"kind": self.kinds[index], "usage": usage, "usage_code": code,
                "district": district, "district_name": self.district_names[district]}

    def base_tiles(self):
        for row in range(self.y0 // self.samples, self.y1 // self.samples):
            for col in range(self.x0 // self.samples, self.x1 // self.samples):
                base_id = f"{col}:{row}"
                col_offset = col * self.samples - self.x0
                row_offset = row * self.samples - self.y0
                locations = Counter()
                types = Counter()
                terrain = Counter()
                for sample_row in range(row_offset, row_offset + self.samples):
                    start = sample_row * self.width + col_offset
                    end = start + self.samples
                    for code, district in zip(self.usage[start:end], self.district_ids[start:end]):
                        if code != 255:
                            terrain[code] += 1
                            types[self.kinds[code]] += 1
                            locations[district] += 1
                if not terrain and base_id not in self.edges:
                    continue
                if types:
                    kind, votes = min(types.items(), key=lambda pair: (-pair[1], pair[0]))
                    index = min((code for code in terrain if self.kinds[code] == kind),
                                key=lambda code: (-terrain[code], code))
                    district = min(locations, key=lambda key: (-locations[key], key == 0, key))
                    dominance = round(votes / terrain.total(), 3) if hasattr(terrain, "total") else round(votes / sum(terrain.values()), 3)
                else:
                    index = district = 0
                    dominance = None
                x, y = col * self.tile_m, row * self.tile_m
                west, south = self.lonlat(x, y)
                east, north = self.lonlat(x + self.tile_m, y + self.tile_m)
                polygons = self.edges.get(base_id, [[[(west, south), (east, south), (east, north),
                                                    (west, north), (west, south)]]])
                yield {"base_id": base_id, "x": x, "y": y, "polygons": polygons,
                       "dominance": dominance, **self._context(index, district)}


def load_terrain(path):
    path = Path(path)
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "rt", encoding="utf-8") as source:
        return Terrain(json.load(source))


def station_context(terrain, station):
    return terrain.classify(station["lon"], station["lat"])


def _road_station(station):
    return (station.get("road_id") is not None or station.get("is_road") is True
            or station.get("context") in {"route", "routier", "routier présumé"})


def _zone_id(kind, district):
    return f"{kind}:{district}"


def _zone_label(kind, district):
    label = LABELS[kind]
    return f"{label} {district}" if district else label


def _donor_distance(donor, point):
    x, y = point
    return (donor["x"]-x)**2 + (donor["y"]-y)**2


def _clip_ring(ring, line):
    if not ring:
        return []
    a, b, c = line
    result = []
    for first, second in zip(ring, ring[1:] + ring[:1]):
        first_distance = a * first[0] + b * first[1] - c
        second_distance = a * second[0] + b * second[1] - c
        first_inside = first_distance <= 1e-8
        second_inside = second_distance <= 1e-8
        if first_inside:
            result.append(first)
        if first_inside != second_inside:
            fraction = first_distance / (first_distance - second_distance)
            result.append((first[0] + fraction * (second[0]-first[0]),
                           first[1] + fraction * (second[1]-first[1])))
    return list(dict.fromkeys(result))


def _signed_area(vertices):
    return 0.5 * sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(vertices, vertices[1:] + vertices[:1]))


def _point_in_ring(point, ring):
    x, y = point
    crossings = sum((a[1] > y) != (b[1] > y) and x < a[0] + (b[0]-a[0]) * (y-a[1]) / (b[1]-a[1])
                    for a, b in zip(ring, ring[1:] + ring[:1]))
    return bool(crossings % 2)


def _clip_polygons(projected, donor, peers):
    near_x, near_y = donor["x"], donor["y"]
    lines = []
    for rival in peers:
        dx, dy = rival["x"]-near_x, rival["y"]-near_y
        if dx or dy:
            norm = math.hypot(dx, dy)
            lines.append((dx / norm, dy / norm,
                          (dx * (near_x+rival["x"]) + dy * (near_y+rival["y"])) / (2 * norm)))
    fragments = []
    for polygon in projected:
        rings = []
        for ring in polygon:
            for line in lines:
                ring = _clip_ring(ring, line)
                if len(ring) < 3:
                    break
            rings.append(ring)
        exterior, *holes = rings
        area = abs(_signed_area(exterior))
        if len(exterior) >= 3 and area > 0.05:
            fragments.append([exterior, *(hole for hole in holes if len(hole) >= 3 and
                              abs(_signed_area(hole)) > 0.05)])
    return fragments


def _centroid(ring):
    cross = [(a, b, a[0]*b[1]-b[0]*a[1]) for a, b in zip(ring, ring[1:] + ring[:1])]
    area = sum(term for _, _, term in cross)
    return (sum((a[0]+b[0])*term for a, b, term in cross) / (3*area),
            sum((a[1]+b[1])*term for a, b, term in cross) / (3*area))


def _geometry(polygons):
    def clean_ring(points):
        vertices = list(dict.fromkeys((round(lon, 8), round(lat, 8)) for lon, lat in points))
        return [*vertices, vertices[0]] if len(vertices) >= 3 else []

    stripped = []
    for polygon in polygons:
        exterior, *holes = [clean_ring(ring) for ring in polygon]
        if exterior:
            stripped.append([exterior, *(hole for hole in holes if hole)])
    if not stripped:
        return None
    if len(stripped) == 1:
        return {"type": "Polygon", "coordinates": stripped[0]}
    return {"type": "MultiPolygon", "coordinates": stripped}


def _outline(areas):
    edges = set()
    for polygons in areas:
        for polygon in polygons:
            for ring in polygon:
                points = [(round(lon, 8), round(lat, 8)) for lon, lat in ring]
                for start, end in zip(points, points[1:]):
                    if start == end:
                        continue
                    edge = tuple(sorted((start, end)))
                    if edge in edges:
                        edges.remove(edge)
                    else:
                        edges.add(edge)
    return {"type": "MultiLineString", "coordinates": sorted(edges)}


def _support(kind, local, same_kind):
    if local:
        return "local"
    if same_kind:
        return "extrapolation_hors_zone"
    return "aucun_capteur_compatible" if kind in ESTIMATED else "usage_non_estime"


def _tile_record(tile, geometry, zone, donor, distance):
    station_id = donor["id"] if donor else None
    label = zone["label"]
    subzone_id = None
    if station_id is not None:
        label += f" – capteur {station_id}"
        subzone_id = f"{zone['id']}:{station_id}"
    return {"id": f"{tile['base_id']}:{station_id}" if donor else tile["base_id"],
            "base_id": tile["base_id"], "x": tile["x"], "y": tile["y"],
            "geometry": geometry, "kind": tile["kind"], "usage": tile["usage"],
            "usage_code": tile["usage_code"], "dominance": tile["dominance"],
            "zone_id": zone["id"], "subzone_id": subzone_id, "label": label, "zone_name": zone["label"],
            "district": tile["district"], "district_name": tile["district_name"],
            "station_id": station_id, "station_name": donor["name"] if donor else None,
            "pm25": donor["pm25"] if donor else None, "distance_m": distance,
            "support": zone["support"], "mean": zone["mean"], "median": zone["median"],
            "station_count": zone["station_count"]}


def _tile_pieces(terrain, tile, zone, donors):
    if len(donors) <= 1:
        donor = donors[0] if donors else None
        point = (tile["x"] + terrain.tile_m / 2, tile["y"] + terrain.tile_m / 2)
        distance = round(math.sqrt(_donor_distance(donor, point))) if donor else None
        yield _tile_record(tile, _geometry(tile["polygons"]), zone, donor, distance)
        return

    projected = [[list(terrain.xy(*point) for point in ring[:-1]) for ring in polygon]
                 for polygon in tile["polygons"]]
    for donor in donors:
        fragments = _clip_polygons(projected, donor, donors)
        if not fragments:
            continue
        point = _centroid(max((part[0] for part in fragments), key=lambda ring: abs(_signed_area(ring))))
        lonlat = [[[terrain.lonlat(*point) for point in ring] for ring in polygon] for polygon in fragments]
        geometry = _geometry(lonlat)
        if geometry:
            distance = round(math.sqrt(_donor_distance(donor, point)))
            yield _tile_record(tile, geometry, zone, donor, distance)


def build_zones(terrain, stations, *, step_m=None):
    """Assign candidate station values without mixing land-use types or road anchors."""
    if step_m is not None and step_m != terrain.tile_m:
        raise ValueError(f"La couche d’usage est préparée pour une maille de {terrain.tile_m} m.")
    station_contexts = {}
    compatible = defaultdict(list)
    for station in stations:
        info = station_context(terrain, station)
        station_id = station["station_id"]
        station_contexts[str(station_id)] = info
        value = station.get("pm25")
        if (_road_station(station) or info["kind"] not in ESTIMATED or value is None or
                not math.isfinite(value) or station.get("exclusion")):
            continue
        x, y = terrain.xy(station["lon"], station["lat"])
        compatible[info["kind"]].append({"id": station_id, "name": station.get("name"), "x": x, "y": y,
                                          "district": info["district"], "pm25": value})
    city_tiles = defaultdict(list)
    for tile in terrain.base_tiles():
        city_tiles[tile["kind"], tile["district"]].append(tile)
    tiles, zones, outlines, subzone_outlines = [], [], [], []
    support_tiles = Counter()
    for (kind, district), base_tiles in sorted(city_tiles.items()):
        same_kind = compatible[kind]
        local = [donor for donor in same_kind if donor["district"] == district]
        support = _support(kind, local, same_kind)
        candidates = sorted(local or same_kind, key=lambda donor: str(donor["id"]), reverse=True)
        donors = list({(donor["x"], donor["y"]): donor for donor in candidates}.values())
        values = [donor["pm25"] for donor in local]
        zone = {"id": _zone_id(kind, district), "label": _zone_label(kind, district), "kind": kind,
                "district": district, "district_name": terrain.district_names[district],
                "station_ids": [donor["id"] for donor in local], "station_count": len(local),
                "mean": statistics.fmean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "tile_count": len(base_tiles), "support": support}
        support_tiles[support] += len(base_tiles)
        pieces_by_subzone = defaultdict(list)
        for tile in base_tiles:
            for piece in _tile_pieces(terrain, tile, zone, donors):
                tiles.append(piece)
                if piece["subzone_id"]:
                    pieces_by_subzone[piece["subzone_id"]].append(piece["geometry"])
        zone["subzone_count"] = len(pieces_by_subzone)
        zones.append(zone)
        outlines.append({"type": "Feature", "geometry": _outline(tile["polygons"] for tile in base_tiles),
                         "properties": zone})
        for subzone_id, geometries in pieces_by_subzone.items():
            polygons = ([item["coordinates"]] if item["type"] == "Polygon" else item["coordinates"]
                        for item in geometries)
            subzone_outlines.append({"type": "Feature", "geometry": _outline(polygons), "properties": {
                "id": subzone_id, "zone_id": zone["id"], "support": support, "kind": kind,
                "subdivided": zone["subzone_count"] > 1,
            }})
    return {"tiles": tiles, "zones": zones, "large_zones": {"type": "FeatureCollection", "features": outlines},
            "subzones": {"type": "FeatureCollection", "features": subzone_outlines},
            "station_contexts": station_contexts,
            "summary": {"tile_m": terrain.tile_m, "terrain_sample_m": terrain.step_m,
                        "big_zones": len(zones), "base_tiles": sum(support_tiles.values()),
                        "rendered_fragments": len(tiles), "support_tiles": dict(support_tiles),
                        "support_zones": dict(Counter(zone["support"] for zone in zones)),
                        "zones_by_kind": dict(Counter(zone["kind"] for zone in zones)),
                        "compatible_donors": {kind: len(compatible[kind]) for kind in sorted(ESTIMATED)}}}
