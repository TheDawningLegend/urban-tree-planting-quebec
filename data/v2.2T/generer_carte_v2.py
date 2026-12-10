"""Générer la carte V2 des zones et axes routiers de Québec."""

import argparse
import base64
import gzip
import importlib.util
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path


VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parents[1]
FIGURES = ROOT / "figures"
MODELS = VERSION / "modèle"
sys.path[:0] = [str(MODELS), str(ROOT / "data" / "v2.T")]
local_dependencies = ROOT / "data" / "pm25" / "_deps"
if importlib.util.find_spec("shapely") is None and local_dependencies.is_dir():
    sys.path.insert(0, str(local_dependencies))

from generer_carte_pm25 import preprocess, station_input, write_text_atomic
from pm25_spatial import load_spatial
from polygones_ml import DEFAULT_AREAS, build_zones, load_terrain, write_gzip
from routes import RoadNetwork
from zones import load_terrain as load_reference_usage


MAP_OUTPUT = FIGURES / "carte_pm25_quebec_v2.html"
STATS_OUTPUT = VERSION / "resultats_v2.json"
DATA_OUTPUT = FIGURES / "donnees_pm25_quebec_v2.geojson.gz"
MAIN_COMMIT = "7a6b6210eedbfe69174bc1c2960fd2d5bbb2f67e"
PREVIOUS_OUTPUTS = {
    FIGURES / "carte_capteurs.html", FIGURES / "carte_pm25_quebec.html",
    FIGURES / "rapport_pm25_quebec.pdf", ROOT / "data" / "pm25" / "extension_stats.json",
}
SOURCES = {
    "pm25": {"name": "RevolvAir · PM2,5 2025", "url": "https://revolvair.org/", "license": "CC BY-NC-SA 4.0"},
    "limites": {"name": "Ville de Québec · Arrondissements", "url": "https://www.donneesquebec.ca/recherche/dataset/5ddf584d-b73d-4cd7-b203-28c3b5364d66", "license": "CC BY 4.0"},
    "quartiers": {"name": "Ville de Québec · Quartiers", "url": "https://www.donneesquebec.ca/recherche/dataset/vque_9", "license": "CC BY 4.0"},
    "usages": {"name": "Ville de Québec · Utilisation du sol", "url": "https://www.donneesquebec.ca/recherche/dataset/vque_54", "license": "CC BY 4.0"},
    "voirie": {"name": "Ville de Québec · Voies publiques", "url": "https://www.donneesquebec.ca/recherche/dataset/vque_18", "license": "CC BY 4.0"},
    "batiments": {"name": "Ville de Québec · Empreintes des bâtiments", "url": "https://www.donneesquebec.ca/recherche/dataset/empreintes-des-batiments", "license": "CC BY 4.0"},
    "fond": {"name": "Esri · World Street Map", "url": "https://www.arcgis.com/home/item.html?id=3b93337983e9436f8db950e38a8629af"},
}


def station_kind(station):
    return "route" if station.get("road_id") is not None else station["land_use"]


def annual_references(stations):
    return [row for row in stations if row["exclusion"] is None and row["pm25"] is not None]


def distance_m(a, b):
    mean_lat = math.radians((a["lat"] + b["lat"]) / 2)
    return 111195.08 * math.hypot(a["lat"] - b["lat"], (a["lon"] - b["lon"]) * math.cos(mean_lat))


def validation_table(anchors):
    """Check spatial transfer on archived summaries, holding out each site once."""
    rows = {}
    for kind in ("residentiel", "industriel", "autre"):
        sites = [row for row in anchors if station_kind(row) == kind]
        nearest_errors, median_errors, local_errors = [], [], []
        for site in sites:
            available = [row for row in sites if row is not site and distance_m(row, site) > 1]
            if not available:
                continue
            local = [row for row in available if row["district"] == site["district"]]
            candidates = local or available
            guess = min(candidates, key=lambda row: (distance_m(row, site), row["station_id"]))["pm25"]
            nearest_errors.append(abs(guess - site["pm25"]))
            median = statistics.median(row["pm25"] for row in available)
            median_errors.append(abs(median - site["pm25"]))
            if local:
                local_errors.append(nearest_errors[-1])
        rows[kind] = {
            "sites": len(sites), "evaluated": len(nearest_errors), "local": len(local_errors),
            "mae_nearest": statistics.fmean(nearest_errors) if nearest_errors else None,
            "mae_median": statistics.fmean(median_errors) if median_errors else None,
            "mae_local": statistics.fmean(local_errors) if local_errors else None,
        }
    return rows


def color_extent(anchors):
    values = [row["pm25"] for row in anchors]
    return [min(values), max(values)] if values else [0, 1]


def coverage_summary(off_road, anchor_sites, road_features):
    grades = Counter((area["kind"], len(area["station_ids"])) for area in off_road["zones"])
    use = Counter(station_kind(row) for row in anchor_sites)
    road_properties = [feature["properties"] for feature in road_features]
    groups = {row.get("road_component_id", row["zone_id"]) for row in road_properties}
    covered = {row.get("road_component_id", row["zone_id"]) for row in road_properties if row["pm25"] is not None}
    shared = {row.get("road_component_id", row["zone_id"]) for row in road_properties if row["station_count"] > 1}
    return {
        "anchors_by_use": dict(use),
        "large_zones": len(off_road["zones"]),
        "zones_by_use": {kind: sum(n for (name, _), n in grades.items() if name == kind)
                         for kind in sorted({name for name, _ in grades})},
        "zones_local_by_use": {kind: sum(n for (name, count), n in grades.items() if name == kind and count)
                               for kind in sorted({name for name, _ in grades})},
        "zones_split_by_use": {kind: sum(n for (name, count), n in grades.items() if name == kind and count > 1)
                               for kind in sorted({name for name, _ in grades})},
        "road_axes": len(groups), "road_axes_anchored": len(covered), "road_axes_shared": len(shared),
        "road_features": len(road_properties), "road_axes_no_anchor": len(groups - covered),
        "road_named_example": next((row for row in road_properties if row["pm25"] is not None), None),
        "pm25_range": color_extent(anchor_sites), "validation": validation_table(anchor_sites),
        "zone_support": dict(Counter(zone["support"] for zone in off_road["zones"])),
        "subzones_with_reference": sum(feature["properties"].get("station_id") is not None
                                      for feature in off_road["subzones"]["features"]),
        "extrapolated_zones_split": sum(row["support"] == "extrapolation_hors_zone" and row["subzone_count"] > 1
                                        for row in off_road["zones"]),
        "example_zone": max((row for row in off_road["zones"] if row["station_ids"]),
                            key=lambda row: len(row["station_ids"]), default=None),
    }


def spatial_export(data):
    """Expose map geometry and values in a single WGS84 GeoJSON collection."""
    features = [{"type": "Feature", "id": "limite_municipale:quebec", "geometry": data["boundary"],
                 "properties": {"couche": "limite_municipale", "nom": "Ville de Québec"}}]
    groups = (("grandes_zones", data["large_zones"]), ("sous_zones", data["zones"]), ("routes", data["roads"]))
    for layer, group in groups:
        for feature in group["features"]:
            properties = feature["properties"]
            identifier = properties.get("subzone_id") or properties["zone_id"]
            features.append({**feature, "id": f"{layer}:{identifier}",
                             "properties": {**properties, "couche": layer, "annee": 2025}})
    for station in data["stations"]:
        features.append({"type": "Feature", "id": f"capteurs:{station['station_id']}",
                         "geometry": {"type": "Point", "coordinates": [station["lon"], station["lat"]]},
                         "properties": {**station, "couche": "capteurs", "annee": 2025}})
    return {
        "type": "FeatureCollection", "name": "pm25_quebec_v2", "features": features,
        "metadata": {
            "coordonnees": "WGS84, longitude puis latitude", "unite_pm25": "µg/m³", "annee_pm25": 2025,
            "signification_autre": "Libellé commercial / touristique pour le groupe des autres usages, qui inclut aussi d’autres types de terrain.",
            "valeur_manquante": "null indique l’absence d’estimation ou de statistique locale.",
            "stats": data["stats"],
        },
    }


def generate(args):
    boundary = load_spatial(args.limites)
    network = RoadNetwork.load(args.voirie)
    terrain = load_terrain(args.terrain)
    reference_usage = load_reference_usage(args.usages_capteurs)
    model = json.loads(args.mesures_ml.read_text(encoding="utf-8"))
    model.update({"name": model["modele"], "macro_f1": model["evaluation"]["modele"]["f1_macro"],
                  "main_commit": MAIN_COMMIT})
    all_stations, count, source = station_input(args, boundary)
    municipal = [row for row in all_stations if boundary.contains(row["lon"], row["lat"])]
    stations = network.classify_stations(municipal)
    for row in stations:
        lon, lat = row["lon"], row["lat"]
        classification = terrain.classify(lon, lat)
        observed = reference_usage.classify(lon, lat)
        row.update({"land_use": observed["kind"], "land_use_model": classification["kind"],
                    "district": classification["district"], "district_name": classification["district_name"]})
        row["context"] = station_kind(row)
        row["retained"] = row["exclusion"] is None and row["pm25"] is not None
    active = annual_references(stations)
    off_road = build_zones(terrain, active)
    roads = network.build_layer(active)
    for feature in roads["features"]:
        properties = feature["properties"]
        properties.setdefault("support", "axe_routier" if properties["pm25"] is not None else "aucun_capteur")
        properties.setdefault("land_use", "route")
    stats = {
        "source": source, "sources": SOURCES, "all_stations": count,
        "municipal_stations": len(stations), "retained_stations": len(active),
        **coverage_summary(off_road, active, roads["features"]),
        "model": model,
        "road_network": roads["stats"],
    }
    data = {"boundary": boundary.boundary, "bounds": boundary.bounds, "stations": stations,
            "zones": off_road["subzones"], "large_zones": off_road["large_zones"],
            "roads": roads, "stats": stats}
    template = (VERSION / "carte_modele.html").read_text(encoding="utf-8")
    vendor = VERSION / "vendor"
    license_text = (vendor / "leaflet.LICENSE").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    compressed = base64.b64encode(gzip.compress(payload, compresslevel=6, mtime=0)).decode("ascii")
    for token, replacement in {
        "__V22_LEAFLET_CSS__": (vendor / "leaflet.css").read_text(encoding="utf-8"),
        "__V22_LEAFLET_JS__": f"/*\n{license_text}\n*/\n" + (vendor / "leaflet.js").read_text(encoding="utf-8"),
        "__V22_DATA__": compressed,
    }.items():
        if template.count(token) != 1:
            raise ValueError(f"Le gabarit doit contenir une occurrence de {token}.")
        template = template.replace(token, replacement)
    write_text_atomic(args.stats, json.dumps(stats, ensure_ascii=False, allow_nan=False, indent=2))
    write_gzip(args.donnees, spatial_export(data))
    write_text_atomic(args.sortie, template)
    print(f"{args.sortie} | {len(active)} capteurs retenus | {stats['large_zones']} grandes zones | {stats['road_axes']} axes")
    print(f"Données géographiques : {args.donnees}")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limites", type=Path, default=FIGURES / "quebec_spatial.geojson.gz")
    parser.add_argument("--voirie", type=Path, default=MODELS / "voirie_quebec.geojson.gz")
    parser.add_argument("--terrain", type=Path, default=DEFAULT_AREAS, help="polygones d’usage issus du modèle")
    parser.add_argument("--usages-capteurs", type=Path, default=FIGURES / "quebec_usages_v2.json.gz",
                        help="référence municipale pour vérifier le contexte des capteurs")
    parser.add_argument("--mesures-ml", type=Path, default=MODELS / "mesures_usages.json")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="carte d’agrégats annuels archivés")
    source.add_argument("--journees", type=Path, help="CSV quotidien d6")
    source.add_argument("--rds", type=Path, help="RDS quotidien d6")
    source.add_argument("--retraiter", action="store_true", help="traiter l’export brut RevolvAir avant la carte")
    parser.add_argument("--rscript", type=Path, help="chemin de Rscript, si nécessaire")
    parser.add_argument("--sortie", type=Path, default=MAP_OUTPUT)
    parser.add_argument("--stats", type=Path, default=STATS_OUTPUT)
    parser.add_argument("--donnees", type=Path, default=DATA_OUTPUT, help="export GeoJSON compressé des données de la carte")
    args = parser.parse_args()
    try:
        outputs = {args.sortie.resolve(), args.stats.resolve(), args.donnees.resolve()}
        inputs = {args.limites, args.voirie, args.terrain, args.usages_capteurs, args.mesures_ml,
                  args.archive, args.rds, args.journees} - {None}
        if outputs & {path.resolve() for path in PREVIOUS_OUTPUTS | inputs} or len(outputs) != 3:
            raise ValueError("Choisissez trois chemins de sortie distincts des entrées et des fichiers précédents.")
        if args.retraiter:
            preprocess(args.rscript)
        generate(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
