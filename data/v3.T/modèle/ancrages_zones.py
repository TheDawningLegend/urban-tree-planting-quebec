"""Attribuer les mesures aux polygones d'usage et estimer certains bords de rue."""

from collections import defaultdict
import math
from statistics import fmean, median

from shapely import STRtree
from shapely.geometry import Point, shape
from shapely.ops import transform

from polygones_ml import DISPLAY_LABELS, USES, collection, feature, local_projection, voronoi_in
from routes import INDEX_STEP_M, metric_xy, valid_value
from routes_mixte import LOCAL_CLASSES


LOCAL_ROAD_DISTANCE_M = 8
ADJACENT_PARCEL_DISTANCE_M = 5
URBAN_CLASSES = LOCAL_CLASSES | {
    "Artère principale", "Artère secondaire", "Collecteur principal", "Collecteur secondaire",
}


def annotate_local_road_proximity(stations, network):
    """Repérer un axe local très proche d'un capteur en zone d'usage indéterminé."""
    for station in stations:
        if station.get("road_id") is not None or station.get("land_use_model") != "inconnu":
            continue
        xy = metric_xy(station["lon"], station["lat"])
        west, south = [math.floor((v - LOCAL_ROAD_DISTANCE_M) / INDEX_STEP_M) for v in xy]
        east, north = [math.floor((v + LOCAL_ROAD_DISTANCE_M) / INDEX_STEP_M) for v in xy]
        candidates = {}
        for x in range(west, east + 1):
            for y in range(south, north + 1):
                for road, segment in network.index.get((x, y), ()):
                    candidates[road.id, segment] = road
        matches = []
        for (road_id, segment), road in candidates.items():
            if not road.classes or not LOCAL_CLASSES.issuperset(road.classes):
                continue
            distance, _ = road.segments[segment].project(xy)
            if distance <= LOCAL_ROAD_DISTANCE_M:
                matches.append((distance, road_id, segment, road))
        if matches:
            distance, road_id, segment, road = min(matches)
            station.update(near_local_road_id=road_id, near_local_road_name=road.name,
                           near_local_road_component_id=road.segment_components[segment],
                           near_local_road_distance_m=round(distance, 2))


def _adjacent_known_region(terrain, point, district):
    candidates = []
    for index in terrain.index.query(point, predicate="dwithin", distance=ADJACENT_PARCEL_DISTANCE_M):
        area, geometry = terrain.regions[index]
        if area["district"] == district and area["kind"] in {"residentiel", "autre"}:
            candidates.append((point.distance(geometry), int(index)))
    return min(candidates)[1] if candidates else None


def _station_references(terrain, stations, roads_by_id):
    contained, direct, roadside = defaultdict(list), defaultdict(list), defaultdict(list)
    for station in stations:
        if not station.get("retained", True) or station.get("exclusion") or not valid_value(station):
            continue
        xy = metric_xy(station["lon"], station["lat"])
        point = Point(xy)
        indices = terrain.index.query(point, predicate="covered_by")
        if not len(indices):
            continue
        index = int(min(indices))
        source = {"id": station["station_id"], "xy": xy, "point": point, "pm25": station["pm25"]}
        contained[index].append(source)
        road_id = station.get("road_id")
        component = station.get("road_component_id")
        road_distance = station.get("road_distance_m")
        inferred = station.get("near_local_road_component_id")
        if road_id is None and not inferred:
            direct[index].append(source)
            continue
        if inferred and road_id is None:
            road_id = station["near_local_road_id"]
            component = inferred
            road_distance = station["near_local_road_distance_m"]
        road = roads_by_id.get(road_id)
        if not component or road is None or not URBAN_CLASSES.intersection(road.classes):
            continue
        reference = {**source, "road_id": road_id, "road_component_id": component,
                     "road_distance_m": road_distance, "road_detected_by_proximity": bool(inferred)}
        area, _ = terrain.regions[index]
        if area["kind"] != "eau":
            roadside[index].append(reference)
        if inferred and area["kind"] == "inconnu":
            adjacent = _adjacent_known_region(terrain, point, area["district"])
            if adjacent is not None:
                roadside[adjacent].append(reference)
    return contained, direct, roadside


def _road_references(roads, components):
    references = defaultdict(list)
    for item in roads["features"]:
        props = item["properties"]
        if props["road_component_id"] in components and valid_value(props):
            geometry = transform(local_projection, shape(item["geometry"]))
            references[props["road_component_id"]].append((props, geometry))
    return references


def _zone_route_estimate(terrain, index, roadside, same_use_regions, road_references):
    """Combiner une zone comparable mesurée et la valeur du tronçon urbain à proximité."""
    _, geometry = terrain.regions[index]
    similar = {other: donors for other, donors in same_use_regions.items() if other != index}
    if not similar:
        return None
    candidates = sorted(roadside, key=lambda ref: (
        geometry.distance(ref["point"]), ref["road_distance_m"] or 0, str(ref["id"]),
    ))
    for station in candidates:
        roads = road_references.get(station["road_component_id"])
        if not roads:
            continue
        road, _ = min(roads, key=lambda item: (
            item[0].get("anchor_id") != station["id"], station["point"].distance(item[1]),
            item[0]["subzone_id"],
        ))
        distance, similar_index = min(
            (station["point"].distance(donor["point"]), region_index)
            for region_index, donors in similar.items() for donor in donors
        )
        similar_area, _ = terrain.regions[similar_index]
        donors = similar[similar_index]
        similar_pm25 = fmean(donor["pm25"] for donor in donors)
        return {
            "road_pm25": road["pm25"], "road_component_id": road["road_component_id"],
            "road_subzone_id": road["subzone_id"], "road_name": road["road_name"],
            "road_method": road.get("method"), "road_distance_m": station["road_distance_m"],
            "road_detected_by_proximity": station["road_detected_by_proximity"],
            "roadside_station_ids": [station["id"]],
            "similar_pm25": similar_pm25, "similar_zone_id": _zone_id(similar_area),
            "similar_zone_name": _zone_label(similar_area),
            "similar_station_ids": [donor["id"] for donor in donors],
            "similar_zone_distance_m": round(distance, 1),
            "weight_road": 0.5, "weight_similar": 0.5,
        }
    return None


def _zone_id(area):
    return f"{area['kind']}:{area['district']}"


def _zone_label(area):
    label, district = DISPLAY_LABELS[area["kind"]], area["district"]
    return f"{label} {district}" if district else label


def _subzones(geometry, properties, donors):
    ordered = sorted(donors, key=lambda donor: str(donor["id"]), reverse=True)
    unique = list({donor["xy"]: donor for donor in ordered}.values())
    pieces = list(voronoi_in(geometry, unique)) if unique else [(None, geometry)]
    result = []
    for donor, part in pieces:
        subzone = {**properties, "subzone_name": properties["zone_name"], "area_m2": round(part.area)}
        if donor is not None:
            point = part.representative_point()
            reference = donor["id"]
            subzone.update(subzone_id=f"{properties['zone_id']}:{reference}",
                           subzone_name=f"{properties['zone_name']} – capteur {reference}",
                           station_id=reference, pm25=donor["pm25"],
                           distance_m=round(math.dist(donor["xy"], (point.x, point.y))))
        result.append(feature(part, subzone))
    return result


def build_zones_v3(terrain, stations, roads, network):
    """Construire les grandes zones et sous-zones à partir de leurs appuis PM2,5."""
    contained, direct, roadside = _station_references(
        terrain, stations, {road.id: road for road in network.roads},
    )
    same_use_regions, same_use_donors = defaultdict(dict), defaultdict(list)
    for index, donors in direct.items():
        area, _ = terrain.regions[index]
        same_use_regions[area["kind"]][index] = donors
        same_use_donors[area["kind"]].extend(donors)
    roadside_components = {ref["road_component_id"] for group in roadside.values() for ref in group}
    road_references = _road_references(roads, roadside_components)
    summaries, large_zones, subzones = [], [], []
    for index, (area, geometry) in enumerate(terrain.regions):
        kind = area["kind"]
        local = direct.get(index, [])
        nearby_road = roadside.get(index, [])
        values = [donor["pm25"] for donor in local]
        mixed = (_zone_route_estimate(terrain, index, nearby_road, same_use_regions[kind], road_references)
                 if not local and nearby_road else None)
        elsewhere = same_use_donors[kind] if kind in USES else []
        donors = local or ([] if mixed else elsewhere)
        if local:
            support = "local"
        elif mixed:
            support = "interpolation_zone_route"
        elif elsewhere:
            support = "extrapolation_hors_zone"
        else:
            support = "aucun_capteur_compatible" if kind in USES else "usage_non_estime"
        mean = fmean(values) if values else None
        concentration = (fmean((mixed["road_pm25"], mixed["similar_pm25"])) if mixed else mean)
        properties = {
            **area, "zone_id": _zone_id(area), "zone_name": _zone_label(area), "land_use": kind,
            "station_count": len(local), "local_station_ids": [donor["id"] for donor in local],
            "contained_station_ids": [ref["id"] for ref in contained.get(index, [])],
            "roadside_station_ids": [ref["id"] for ref in nearby_road],
            "mean": mean, "median": median(values) if values else None, "pm25": concentration,
            "area_m2": round(geometry.area), "support": support,
        }
        if mixed:
            properties["zone_route_interpolation"] = mixed
        pieces = _subzones(geometry, properties, donors)
        large_zones.append(feature(geometry, properties))
        subzones.extend(pieces)
        summaries.append({"id": properties["zone_id"], "label": properties["zone_name"],
                          "station_ids": properties["local_station_ids"],
                          "subzone_count": len(pieces) if donors else 0, **properties})
    stats = {
        "local_road_distance_m": LOCAL_ROAD_DISTANCE_M,
        "adjacent_parcel_distance_m": ADJACENT_PARCEL_DISTANCE_M,
        "retained_near_local_road": sum(bool(row.get("near_local_road_component_id")) for row in stations),
        "direct_zones": sum(row["support"] == "local" for row in summaries),
        "mixed_zone_count": sum(row["support"] == "interpolation_zone_route" for row in summaries),
        "missing_despite_contained_station": [row["zone_id"] for row in summaries
                                              if row["contained_station_ids"] and row["pm25"] is None],
    }
    return {"zones": summaries, "large_zones": collection(large_zones), "subzones": collection(subzones),
            "stats": stats}
