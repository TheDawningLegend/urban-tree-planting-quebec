"""Construire et interroger la surface continue de PM2,5 de la V5."""

from itertools import combinations
import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from shapely import intersects_xy, make_valid, prepare
from shapely.geometry import shape
from shapely.ops import transform

from polygones_ml import local_projection, polygonal
from routes import ORIGIN_LAT, ORIGIN_LON, X_METRES, Y_METRES, metric_xy, valid_value


MAX_GRID_NODES = 750_000


def _project(geometry):
    return polygonal(make_valid(transform(local_projection, shape(geometry))))


def _coordinates(bounds, step):
    west, south, east, north = bounds
    # Laisser une maille périphérique pour interpoler sur le contour municipal.
    xmin = math.floor(west / step) * step - step
    ymin = math.floor(south / step) * step - step
    width = math.ceil((east - xmin) / step) + 2
    height = math.ceil((north - ymin) / step) + 2
    if width * height > MAX_GRID_NODES:
        raise ValueError(f"Grille trop large ({width * height} nœuds). Augmenter le pas en mètres.")
    return xmin + step * np.arange(width), ymin + step * np.arange(height)


def _station_rows(features, municipality):
    retained = []
    for feature in features:
        row = feature["properties"]
        if row.get("exclusion") or row.get("retained") is False or not valid_value(row):
            continue
        point = feature.get("geometry")
        if not point or point["type"] != "Point":
            continue
        lon, lat = point["coordinates"][:2]
        x, y = metric_xy(lon, lat)
        if intersects_xy(municipality, x, y):
            retained.append({"id": row["station_id"], "lon": lon, "lat": lat, "x_m": x, "y_m": y,
                             "pm25": row["pm25"]})
    return sorted(retained, key=lambda row: str(row["id"]))


def _rasterize(features, xs, ys, in_city):
    base = np.full(in_city.shape, np.nan)
    usable = 0
    for feature in sorted(features, key=lambda item: str(item.get("id", ""))):
        if not valid_value(feature["properties"]) or not feature.get("geometry"):
            continue
        area = _project(feature["geometry"])
        if area.is_empty:
            continue
        usable += 1
        prepare(area)
        west, south, east, north = area.bounds
        cols = slice(xs.searchsorted(west), xs.searchsorted(east, side="right"))
        rows = slice(ys.searchsorted(south), ys.searchsorted(north, side="right"))
        window = base[rows, cols]
        uncovered = in_city[rows, cols] & np.isnan(window)
        # Tester uniquement les nœuds municipaux encore disponibles. Les
        # chevauchements de contours ne multiplient pas le poids d’un nœud.
        row_index, col_index = np.nonzero(uncovered)
        if row_index.size:
            hits = intersects_xy(area, xs[cols][col_index], ys[rows][row_index])
            window[row_index[hits], col_index[hits]] = feature["properties"]["pm25"]
    return base, usable


def build_surface(export_v4, *, step_m=50, sigma_m=225, anchor_radius_m=100, transition_m=100):
    """Lisser les valeurs V4 sur une grille affinée par des ancrages analytiques."""
    parameters = (step_m, sigma_m, anchor_radius_m, transition_m)
    if any(not math.isfinite(number) or number <= 0 for number in parameters):
        raise ValueError("Le pas, le lissage, le rayon et la transition doivent être positifs et finis.")
    layers = {}
    for item in export_v4["features"]:
        layer = item["properties"].get("couche")
        if layer in {"limite_municipale", "sous_sous_zones", "capteurs"}:
            layers.setdefault(layer, []).append(item)
    limits = layers.get("limite_municipale", [])
    if len(limits) != 1 or not limits[0].get("geometry"):
        raise ValueError("L’export V4 doit fournir une limite municipale polygonale.")
    boundary = limits[0]["geometry"]
    municipality = _project(boundary)
    if municipality.is_empty:
        raise ValueError("La limite municipale est vide.")
    prepare(municipality)
    xs, ys = _coordinates(municipality.bounds, step_m)
    in_city = intersects_xy(municipality, xs[np.newaxis, :], ys[:, np.newaxis])
    base, available_areas = _rasterize(layers.get("sous_sous_zones", []), xs, ys, in_city)
    known = np.isfinite(base)
    source_nodes = int(np.count_nonzero(known))
    if not source_nodes:
        raise ValueError("Aucun nœud de grille ne reçoit de PM2,5 d’une sous-zone V4. Vérifier les valeurs ou réduire le pas.")

    # Prolonger les données manquantes avec le nœud source le plus proche,
    # y compris autour de la limite, puis adoucir les raccords spatiaux.
    source_distances, source_indices = distance_transform_edt(~known, sampling=step_m, return_indices=True)
    continued = base[tuple(source_indices)]
    smoothed = gaussian_filter(continued, sigma_m / step_m, mode="nearest")
    stations = _station_rows(layers.get("capteurs", []), municipality)
    separations = [math.hypot(a["x_m"] - b["x_m"], a["y_m"] - b["y_m"])
                   for a, b in combinations(stations, 2)]
    city_values = smoothed[in_city]
    city_min, city_max = float(city_values.min()), float(city_values.max())
    pm25_range = [min([city_min, *(row["pm25"] for row in stations)]),
                  max([city_max, *(row["pm25"] for row in stations)])]
    municipal_nodes = int(np.count_nonzero(in_city))
    surface = {
        "boundary": boundary,
        "projection": {"origin_lon": ORIGIN_LON, "origin_lat": ORIGIN_LAT,
                       "x_m_per_deg": X_METRES, "y_m_per_deg": Y_METRES},
        "grid": {
            "xmin_m": float(xs[0]), "ymin_m": float(ys[0]), "step_m": step_m,
            "width": len(xs), "height": len(ys),
            "values": smoothed.round(3).ravel().tolist(),
            "mask": in_city.astype(np.uint8).ravel().tolist(),
            "source_distance_m": source_distances.round().astype(np.int32).ravel().tolist(),
        },
        "stations": stations,
        "anchor_radius_m": anchor_radius_m, "transition_m": transition_m, "sigma_m": sigma_m,
    }
    stats = {
        "grid_nodes": len(xs) * len(ys), "municipal_nodes": municipal_nodes,
        "source_nodes": source_nodes, "completed_nodes": municipal_nodes - source_nodes,
        "source_polygons": available_areas, "retained_stations": len(stations),
        "overlapping_station_pairs": sum(distance < 2 * anchor_radius_m for distance in separations),
        "coincident_station_pairs": sum(distance < 1e-7 for distance in separations),
        "pm25_range": pm25_range, "max_source_distance_m": int(round(source_distances[in_city].max())),
        "step_m": step_m, "sigma_m": sigma_m, "anchor_radius_m": anchor_radius_m, "transition_m": transition_m,
    }
    return surface, stats


def _interpolate_base(grid, x, y):
    u = (x - grid["xmin_m"]) / grid["step_m"]
    v = (y - grid["ymin_m"]) / grid["step_m"]
    col, row = math.floor(u), math.floor(v)
    width = grid["width"]
    if not (0 <= col < width - 1 and 0 <= row < grid["height"] - 1):
        return None
    col_part, row_part = u - col, v - row
    index = row * width + col
    values = grid["values"]
    south = (1 - col_part) * values[index] + col_part * values[index + 1]
    north = (1 - col_part) * values[index + width] + col_part * values[index + width + 1]
    return (1 - row_part) * south + row_part * north


def sample_surface(surface, lon, lat):
    """Évaluer une coordonnée WGS84 dans Québec, en µg/m³, ou renvoyer None."""
    if not (math.isfinite(lon) and math.isfinite(lat) and intersects_xy(shape(surface["boundary"]), lon, lat)):
        return None
    projection = surface["projection"]
    x = (lon - projection["origin_lon"]) * projection["x_m_per_deg"]
    y = (lat - projection["origin_lat"]) * projection["y_m_per_deg"]
    base = _interpolate_base(surface["grid"], x, y)
    if base is None:
        return None
    radius = surface["anchor_radius_m"]
    transition = surface["transition_m"]
    references = [(math.hypot(station["x_m"] - x, station["y_m"] - y), str(station["id"]), station["pm25"])
                  for station in surface["stations"]]
    if references:
        distance, _, value = min(references)
        if distance <= radius + 1e-7:
            return value
    correction, weight_total = 0.0, 1.0
    for distance, _, value in references:
        if distance >= radius + transition:
            continue
        t = (distance - radius) / transition
        eased = t * t * (3 - 2 * t)
        weight = (1 - eased) / max(eased, 1e-12)
        correction += weight * (value - base)
        weight_total += weight
    return base + correction / weight_total
