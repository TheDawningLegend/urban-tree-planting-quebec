"""Générer la carte V3 de Québec, ses données géographiques et ses métriques."""

import argparse
import subprocess
import sys
from pathlib import Path

from rendu import FIGURES, V2, V3, check_outputs, output_paths, read_json, write_outputs
from generer_carte_v2 import (
    RoadNetwork, SOURCES, annual_references, coverage_summary, load_reference_usage,
    load_spatial, load_terrain, preprocess, station_input, station_kind,
)


MODELS = V3 / "modèle"
sys.path.insert(0, str(MODELS))

from routes_mixte import fill_local_roads
from ancrages_zones import annotate_local_road_proximity, build_zones_v3


def generate(args, outputs):
    boundary = load_spatial(args.limites)
    network = RoadNetwork.load(args.voirie)
    terrain = load_terrain(args.terrain)
    reference_usage = load_reference_usage(args.usages_capteurs)
    all_stations, count, source = station_input(args, boundary)
    stations = network.classify_stations([row for row in all_stations if boundary.contains(row["lon"], row["lat"])])
    for row in stations:
        lon, lat = row["lon"], row["lat"]
        usage = terrain.classify(lon, lat)
        observed = reference_usage.classify(lon, lat)
        row.update({"land_use": observed["kind"], "land_use_model": usage["kind"],
                    "district": usage["district"], "district_name": usage["district_name"]})
        row["context"] = station_kind(row)
        row["retained"] = row["exclusion"] is None and row["pm25"] is not None
    active = annual_references(stations)
    annotate_local_road_proximity(active, network)
    roads = network.build_layer(active)
    for feature in roads["features"]:
        props = feature["properties"]
        props["support"] = "axe_routier" if props["pm25"] is not None else "aucun_capteur"
        props["land_use"] = "route"
    estimated_roads, road_stats = fill_local_roads(roads, network, active, read_json(args.quartiers))
    zones = build_zones_v3(terrain, active, estimated_roads, network)
    coverage = coverage_summary(zones, active, roads["features"])
    industry = read_json(args.mesures_industrie)
    evaluation = industry.get("evaluation", {}).get("modele_v3", {})
    stats = {"source": source, "sources": {**SOURCES, "affectations": {
        "name": "Ville de Québec · Grandes affectations du territoire",
        "url": "https://www.donneesquebec.ca/recherche/dataset/grandes-affectations-du-territoire",
        "license": "CC BY 4.0",
    }}, "all_stations": count, "municipal_stations": len(stations), "retained_stations": len(active),
        **coverage, "model": {"name": "ExtraTrees, usages du sol et affectations municipales",
                              "macro_f1": evaluation.get("f1_macro"),
                              "evaluation": {"modele": evaluation}},
        "industrie_v3": industry, "routes_v3": road_stats, "ancrages_v3": zones["stats"],
        "road_network": roads.get("stats", {}), "sous_zones_v3": len(zones["subzones"]["features"])}
    data = {"boundary": boundary.boundary, "bounds": boundary.bounds, "stations": stations,
            "zones": zones["subzones"], "large_zones": zones["large_zones"], "roads": estimated_roads, "stats": stats}
    if args.industrie_observee:
        data["observed_industry"] = read_json(args.industrie_observee)
    write_outputs(data, 3, outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limites", type=Path, default=FIGURES / "quebec_spatial.geojson.gz")
    parser.add_argument("--voirie", type=Path, default=V2 / "modèle" / "voirie_quebec.geojson.gz")
    parser.add_argument("--terrain", type=Path, default=MODELS / "polygones_usages_v3.geojson.gz")
    parser.add_argument("--usages-capteurs", type=Path, default=FIGURES / "quebec_usages_v2.json.gz")
    parser.add_argument("--quartiers", type=Path, default=MODELS / "quartiers_quebec.geojson.gz")
    parser.add_argument("--mesures-industrie", type=Path, default=MODELS / "mesures_industrie.json")
    reference = MODELS / "industrie_observee_quebec.geojson.gz"
    parser.add_argument("--industrie-observee", type=Path, default=reference if reference.is_file() else None,
                        help="contours industriels de l’inventaire municipal")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path)
    source.add_argument("--journees", type=Path, help="CSV quotidien d6")
    source.add_argument("--rds", type=Path, help="RDS quotidien d6")
    source.add_argument("--retraiter", action="store_true", help="recalculer d6 à partir de l’export RevolvAir")
    parser.add_argument("--rscript", type=Path)
    map_path, geojson_path, stats_path = output_paths(3, V3)
    parser.add_argument("--sortie", type=Path, default=map_path)
    parser.add_argument("--donnees", type=Path, default=geojson_path)
    parser.add_argument("--stats", type=Path, default=stats_path)
    args = parser.parse_args()
    outputs = args.sortie, args.donnees, args.stats
    try:
        check_outputs(outputs, [args.limites, args.voirie, args.terrain, args.usages_capteurs,
                                args.quartiers, args.mesures_industrie, args.industrie_observee,
                                args.archive, args.journees, args.rds], 3)
        if args.retraiter:
            preprocess(args.rscript)
        generate(args, outputs)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
