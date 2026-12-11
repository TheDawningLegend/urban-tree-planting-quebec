"""Estimer les PM2,5 de la voirie à partir des routes et quartiers mesurés."""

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
EXTRAPOLATION_METHOD = "road_quartier_extrapolation_50_50"
SINGLE_SOURCE_METHOD = "road_quartier_reference_unique"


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
        if any(station.get(key) is not None for key in ("road_id", "road_component_id", "near_local_road_component_id")):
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
    distance = None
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
            gap = geometry.distance(road_geometry)
            distance = gap if distance is None else min(distance, gap)
    return station_values, sorted(components), distance


def _nearest(geometry, index, references):
    """Renvoyer les références à distance minimale, avec un ordre déterministe."""
    if not references or geometry.is_empty:
        return [], None
    indices, distances = index.query_nearest(geometry, return_distance=True)
    return [references[i] for i in sorted(indices)], float(min(distances))


def _major_measured_references(references, roads_by_id):
    result = []
    for reference in references:
        properties, _, _ = reference
        road = roads_by_id[properties["road_id"]]
        if any(road.segments[i].major for i in road.components[properties["road_component_id"]]):
            result.append(reference)
    return result


def _estimate(road_mean, quartier_mean, direct):
    if road_mean is not None and quartier_mean is not None:
        method = METHOD if direct else EXTRAPOLATION_METHOD
        return (road_mean + quartier_mean) / 2, method, 0.5, 0.5
    if road_mean is not None:
        return road_mean, SINGLE_SOURCE_METHOD, 1.0, 0.0
    if quartier_mean is not None:
        return quartier_mean, SINGLE_SOURCE_METHOD, 0.0, 1.0
    return None, None, None, None


def fill_local_roads(roads, network, stations, quartiers):
    """Estimer les composantes sans référence à partir des seules mesures conservées."""
    retained = {row["station_id"]: row for row in stations
                if row.get("retained", True) and row.get("exclusion") is None and valid_value(row)}
    roads_by_id = {road.id: road for road in network.roads}
    features = roads["features"]
    road_index, references = _measured_road_references(features, roads_by_id, retained)
    major_references = _major_measured_references(references, roads_by_id)
    if major_references:
        alternative_road_refs = major_references
        alternative_road_index = STRtree([geometry for _, geometry, _ in major_references])
        alternative_road_basis = "nearest_measured_major_road"
    else:
        alternative_road_refs = references
        alternative_road_index = road_index
        alternative_road_basis = "nearest_measured_road"
    quartier_index, quartier_summaries = _quartiers_with_observations(quartiers, retained)
    measured_quartiers = sorted(quartier_summaries)
    measured_quartier_index = STRtree([quartier_index.geometries[i] for i in measured_quartiers])
    stats = {
        "road_contact_tolerance_m": ENDPOINT_LIMIT_M,
        "quartier_proximity_m": QUARTIER_PROXIMITY_M,
        "measured_road_stations": len({p["anchor_id"] for p, _, _ in references}),
        "quartiers_with_non_road_observations": len(quartier_summaries),
        "eligible_local_components": 0,
        "estimated_local_components": 0,
        "estimated_direct_components": 0,
        "estimated_extrapolated_components": 0,
        "estimated_single_source_components": 0,
        "missing_road_only": 0,
        "missing_quartier_only": 0,
        "missing_both": 0,
    }
    updated_features = []
    for feature in features:
        props = feature["properties"]
        road = roads_by_id[props["road_id"]]
        if props.get("pm25") is not None or props.get("anchor_id") is not None:
            updated_features.append(feature)
            continue

        local = bool(road.classes) and LOCAL_CLASSES.issuperset(road.classes)
        geometry = _metric_geometry(feature)
        endpoints = MultiPoint(_endpoints(road, props["road_component_id"]))
        road_values, road_components, road_distance = _touching_road_refs(
            geometry, endpoints, road.id, road_index, references, retained,
        )
        nearby = quartier_index.query(geometry, predicate="dwithin", distance=QUARTIER_PROXIMITY_M)
        nearby_measured = [i for i in sorted(nearby) if i in quartier_summaries]
        direct = bool(road_values and nearby_measured)
        if local:
            stats["eligible_local_components"] += 1
            if direct:
                stats["estimated_local_components"] += 1
            elif not road_values and not nearby_measured:
                stats["missing_both"] += 1
            elif not road_values:
                stats["missing_road_only"] += 1
            else:
                stats["missing_quartier_only"] += 1

        road_basis = "touching_measured_roads" if road_values else None
        if not road_values:
            nearest_roads, road_distance = _nearest(geometry, alternative_road_index, alternative_road_refs)
            road_values = {props["anchor_id"]: retained[props["anchor_id"]]["pm25"] for props, _, _ in nearest_roads}
            road_components = sorted({props["road_component_id"] for props, _, _ in nearest_roads})
            if road_values:
                road_basis = alternative_road_basis

        if nearby_measured:
            quartier_distance = min(geometry.distance(quartier_index.geometries[i]) for i in nearby_measured)
            quartier_basis = "nearby_measured_quartiers"
            quartier_refs = [quartier_summaries[i] for i in nearby_measured]
        else:
            nearest_quartiers, quartier_distance = _nearest(geometry, measured_quartier_index, measured_quartiers)
            quartier_basis = "nearest_measured_quartier" if nearest_quartiers else None
            quartier_refs = [quartier_summaries[i] for i in nearest_quartiers]

        road_mean = fmean(road_values.values()) if road_values else None
        quartier_mean = fmean(row["pm25_mean"] for row in quartier_refs) if quartier_refs else None
        estimate, method, road_weight, quartier_weight = _estimate(road_mean, quartier_mean, direct)
        if method == METHOD:
            stats["estimated_direct_components"] += 1
        elif method == EXTRAPOLATION_METHOD:
            stats["estimated_extrapolated_components"] += 1
        elif method == SINGLE_SOURCE_METHOD:
            stats["estimated_single_source_components"] += 1

        provenance = {
            "road_neighbour_ids": road_components,
            "road_neighbour_station_ids": sorted(road_values, key=str),
            "road_pm25_mean": road_mean,
            "road_reference_basis": road_basis,
            "road_reference_distance_m": round(road_distance, 1) if road_distance is not None else None,
            "quartiers": quartier_refs,
            "quartiers_pm25_mean": quartier_mean,
            "quartiers_reference_basis": quartier_basis,
            "quartiers_reference_distance_m": round(quartier_distance, 1) if quartier_distance is not None else None,
            "weight_road": road_weight,
            "weight_quartiers": quartier_weight,
        }
        properties = {**props, "road_classes": road.classes, "road_interpolation": provenance}
        if estimate is not None:
            support = "interpolation_route_quartiers" if direct else "extrapolation_route_quartiers"
            properties.update(pm25=estimate, method=method, coverage="estimated", support=support)
        updated_features.append({**feature, "properties": properties})

    components = {feature["properties"]["road_component_id"] for feature in updated_features}
    covered = {feature["properties"]["road_component_id"] for feature in updated_features
               if valid_value(feature["properties"])}
    stats["covered_components"] = len(covered)
    stats["uncovered_components"] = len(components - covered)
    return {**roads, "features": updated_features}, stats
