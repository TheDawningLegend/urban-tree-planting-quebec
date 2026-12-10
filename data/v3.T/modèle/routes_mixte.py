"""Estimer les PM2,5 des voies locales par les routes et quartiers voisins."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from shapely import STRtree, make_valid
from shapely.geometry import MultiPoint, Point, shape
from shapely.ops import transform

from polygones_ml import local_projection
from routes import ENDPOINT_LIMIT_M, metric_xy, valid_value


LOCAL_CLASSES = {"Locale principale", "Locale secondaire", "Locale tertiaire"}
QUARTIER_PROXIMITY_M = 30
METHOD = "road_neighbours_quartiers_50_50"


def _metric_geometry(feature):
    return transform(local_projection, shape(feature["geometry"]))


def _quartiers_with_observations(source, stations):
    """Rattacher chaque mesure non routière à un seul quartier officiel."""
    data = source if isinstance(source, dict) else json.loads(Path(source).read_text(encoding="utf-8-sig"))
    features = sorted(data["features"], key=lambda item: int(item["properties"]["ID"]))
    geometries = [make_valid(_metric_geometry(feature)) for feature in features]
    index = STRtree(geometries)
    by_quartier = defaultdict(list)
    for station in stations.values():
        if station.get("road_id") is not None or station.get("road_component_id") is not None:
            continue
        location = Point(metric_xy(station["lon"], station["lat"]))
        matches = index.query(location, predicate="covered_by")
        if len(matches):
            by_quartier[int(min(matches))].append(station)

    summaries = {}
    for index_number, observations in by_quartier.items():
        properties = features[index_number]["properties"]
        summaries[index_number] = {
            "id": int(properties["ID"]),
            "name": properties["NOM"],
            "pm25_mean": fmean(row["pm25"] for row in observations),
            "station_ids": sorted((row["station_id"] for row in observations), key=str),
        }
    return index, summaries


def _endpoints(road, component_id):
    return [point for index in road.components[component_id]
            for point in (road.segments[index].metric[0], road.segments[index].metric[-1])]


def _measured_road_references(features, roads_by_id, retained):
    references = []
    for feature in features:
        properties = feature["properties"]
        station_id = properties.get("anchor_id")
        if station_id not in retained or not valid_value(properties):
            continue
        geometry = _metric_geometry(feature)
        if geometry.is_empty:
            continue
        road = roads_by_id[properties["road_id"]]
        endpoints = _endpoints(road, properties["road_component_id"])
        # Écarter les nouvelles extrémités créées par une séparation entre capteurs.
        nodes = MultiPoint([node for node in endpoints if geometry.distance(Point(node)) <= 0.02])
        references.append((properties, geometry, nodes))
    return STRtree([geometry for _, geometry, _ in references]), references


def _touching_road_refs(geometry, endpoints, road_id, index, references, retained):
    station_values = {}
    components = set()
    for candidate in index.query(geometry, predicate="dwithin", distance=ENDPOINT_LIMIT_M):
        properties, road_geometry, road_endpoints = references[candidate]
        if properties["road_id"] == road_id:
            continue
        # Demander un nœud de la voirie à la jonction pour éviter les simples croisements de lignes.
        if (endpoints.distance(road_geometry) <= ENDPOINT_LIMIT_M
                or road_endpoints.distance(geometry) <= ENDPOINT_LIMIT_M):
            station_id = properties["anchor_id"]
            station_values[station_id] = retained[station_id]["pm25"]
            components.add(properties["road_component_id"])
    return station_values, sorted(components)


def fill_local_roads(roads, network, stations, quartiers):
    """Renvoyer la couche routière et le bilan, sans réutiliser les nouvelles estimations."""
    retained = {row["station_id"]: row for row in stations
                if row.get("retained", True) and row.get("exclusion") is None and valid_value(row)}
    roads_by_id = {road.id: road for road in network.roads}
    features = roads["features"]
    road_index, references = _measured_road_references(features, roads_by_id, retained)
    quartier_index, quartier_summaries = _quartiers_with_observations(quartiers, retained)
    stats = {
        "road_contact_tolerance_m": ENDPOINT_LIMIT_M,
        "quartier_proximity_m": QUARTIER_PROXIMITY_M,
        "measured_road_stations": len({p["anchor_id"] for p, _, _ in references}),
        "quartiers_with_non_road_observations": len(quartier_summaries),
        "eligible_local_components": 0,
        "estimated_local_components": 0,
        "missing_road_only": 0,
        "missing_quartier_only": 0,
        "missing_both": 0,
    }
    updated_features = []
    for feature in features:
        props = feature["properties"]
        road = roads_by_id[props["road_id"]]
        if props.get("pm25") is not None or props.get("anchor_id") is not None or not road.classes:
            updated_features.append(feature)
            continue
        if not LOCAL_CLASSES.issuperset(road.classes):
            updated_features.append(feature)
            continue

        stats["eligible_local_components"] += 1
        geometry = _metric_geometry(feature)
        endpoints = MultiPoint(_endpoints(road, props["road_component_id"]))
        road_values, road_components = _touching_road_refs(
            geometry, endpoints, road.id, road_index, references, retained,
        )
        nearby = quartier_index.query(geometry, predicate="dwithin", distance=QUARTIER_PROXIMITY_M)
        quartier_refs = [quartier_summaries[i] for i in sorted(nearby) if i in quartier_summaries]
        road_mean = fmean(road_values.values()) if road_values else None
        quartier_mean = fmean(row["pm25_mean"] for row in quartier_refs) if quartier_refs else None
        estimate = None
        if road_mean is not None and quartier_mean is not None:
            estimate = 0.5 * road_mean + 0.5 * quartier_mean
            stats["estimated_local_components"] += 1
        elif road_mean is None and quartier_mean is None:
            stats["missing_both"] += 1
        elif road_mean is None:
            stats["missing_road_only"] += 1
        else:
            stats["missing_quartier_only"] += 1

        provenance = {
            "road_neighbour_ids": road_components,
            "road_neighbour_station_ids": sorted(road_values, key=str),
            "road_pm25_mean": road_mean,
            "quartiers": quartier_refs,
            "quartiers_pm25_mean": quartier_mean,
            "weight_road": 0.5,
            "weight_quartiers": 0.5,
        }
        properties = {**props, "road_classes": road.classes, "road_interpolation": provenance}
        if estimate is not None:
            properties.update(pm25=estimate, method=METHOD, coverage="estimated", support="interpolation_route_quartiers")
        updated_features.append({**feature, "properties": properties})

    return {**roads, "features": updated_features}, stats
