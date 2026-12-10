"""Générer la préversion V4 à partir de l’export GeoJSON de la V3."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path


V4 = Path(__file__).resolve().parent
V3 = V4.with_name("v3.T")
sys.path[:0] = [str(V3), str(V4 / "modèle")]

from rendu import FIGURES, check_outputs, output_paths, read_json, write_outputs
from raffiner_zones import raffiner_sous_zones


def generate(args, outputs):
    previous = read_json(args.entree)
    if previous.get("metadata", {}).get("version") != 3:
        raise ValueError("L’entrée doit être un export géographique de la V3.")
    layers = defaultdict(list)
    for feature in previous["features"]:
        properties = dict(feature["properties"])
        name = properties.pop("couche")
        properties.pop("annee", None)
        layers[name].append({"type": "Feature", "geometry": feature["geometry"], "properties": properties})
    boundary = layers["limite_municipale"][0]["geometry"]
    baseline = {"type": "FeatureCollection", "features": layers["sous_zones"]}
    stations = [feature["properties"] for feature in layers["capteurs"]]
    refined, metrics = raffiner_sous_zones(baseline, stations, distance_min_m=args.distance_min,
                                         largeur_bande_m=args.largeur_bande)
    data = {"boundary": boundary, "stations": stations, "zones": refined, "baseline_zones": baseline,
            "large_zones": {"type": "FeatureCollection", "features": layers["grandes_zones"]},
            "roads": {"type": "FeatureCollection", "features": layers["routes"]},
            "stats": {**previous["metadata"]["stats"], "raffinement_v4": metrics}}
    if layers["industrie_observee"]:
        data["observed_industry"] = {"type": "FeatureCollection", "features": layers["industrie_observee"]}
    write_outputs(data, 4, outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entree", type=Path, default=FIGURES / "donnees_pm25_quebec_v3.geojson.gz")
    parser.add_argument("--distance-min", type=float, help="distance minimale de raffinement, en mètres")
    parser.add_argument("--largeur-bande", type=float, help="largeur maximale de l’influence voisine, en mètres")
    map_path, geojson_path, stats_path = output_paths(4, V4)
    parser.add_argument("--sortie", type=Path, default=map_path)
    parser.add_argument("--donnees", type=Path, default=geojson_path)
    parser.add_argument("--stats", type=Path, default=stats_path)
    args = parser.parse_args()
    outputs = args.sortie, args.donnees, args.stats
    try:
        check_outputs(outputs, [args.entree], 4)
        generate(args, outputs)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
