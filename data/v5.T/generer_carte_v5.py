"""Générer la surface continue de PM2,5 à partir du GeoJSON V4."""

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path


V5 = Path(__file__).resolve().parent
sys.path[:0] = [str(V5.with_name("v3.T")), str(V5 / "modèle")]
local_ml_dependencies = V5.parent / "pm25" / "_ml_deps"
if importlib.util.find_spec("scipy") is None and local_ml_dependencies.is_dir():
    sys.path.insert(0, str(local_ml_dependencies))

from rendu import FIGURES, check_outputs, read_json, write_gzip, write_text_atomic
from rendu_carte import write_v5_map
from surface_pm25 import build_surface, sample_surface


DEFAULT_SOURCE = FIGURES / "donnees_pm25_quebec_v4.geojson.gz"
DEFAULT_MAP = FIGURES / "carte_pm25_quebec_v5.html"
DEFAULT_SURFACE = FIGURES / "surface_pm25_quebec_v5.json.gz"
DEFAULT_STATS = V5 / "resultats_v5.json"


def feature_collection(features):
    return {"type": "FeatureCollection", "features": features}


def map_data(v4, surface, stats):
    layers = defaultdict(list)
    for feature in v4["features"]:
        layers[feature["properties"]["couche"]].append(feature)
    return {
        "boundary": layers["limite_municipale"][0]["geometry"],
        "stations": [feature["properties"] for feature in layers["capteurs"]],
        "roads": feature_collection(layers["routes"]),
        "zones": feature_collection(layers["sous_sous_zones"]),
        "baseline_zones": feature_collection(layers["sous_zones"]),
        "large_zones": feature_collection(layers["grandes_zones"]),
        "observed_industry": feature_collection(layers["industrie_observee"]),
        "surface": surface,
        "stats": {**v4["metadata"]["stats"], "surface_v5": stats},
    }


def generate(args):
    check_outputs((args.sortie, args.donnees, args.stats), [args.entree], 5)
    v4 = read_json(args.entree)
    if v4.get("metadata", {}).get("version") != 4:
        raise ValueError("L’entrée doit être un export géographique de la V4.")
    surface, metrics = build_surface(v4, step_m=args.pas, sigma_m=args.sigma, transition_m=args.transition)
    info = {
        "version": 5,
        "annee_pm25": v4["metadata"]["annee_pm25"],
        "unite_pm25": "µg/m³",
        "modele": "Prolongement par la valeur de sous-zone la plus proche, puis noyau gaussien",
        "source_v4": args.entree.name,
        "sha256_source_v4": hashlib.sha256(args.entree.read_bytes()).hexdigest(),
        **metrics,
    }
    surface_export = {"metadata": info, "surface": surface}
    write_gzip(args.donnees, surface_export)
    write_text_atomic(args.stats, json.dumps(info, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    write_v5_map(map_data(v4, surface, info), args.sortie)
    print(f"{args.sortie}\n{args.donnees}\n{args.stats}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entree", type=Path, default=DEFAULT_SOURCE, help="GeoJSON V4")
    parser.add_argument("--sortie", type=Path, default=DEFAULT_MAP, help="carte HTML")
    parser.add_argument("--donnees", type=Path, default=DEFAULT_SURFACE, help="surface JSON compressée")
    parser.add_argument("--stats", type=Path, default=DEFAULT_STATS, help="bilan JSON")
    parser.add_argument("--pas", type=float, default=50, help="pas de calcul, en mètres")
    parser.add_argument("--sigma", type=float, default=225, help="écart-type du noyau, en mètres")
    parser.add_argument("--transition", type=float, default=100, help="largeur de transition après le disque, en mètres")
    parser.add_argument("--point", type=float, nargs=2, metavar=("LONGITUDE", "LATITUDE"),
                        help="interroger une surface V5 déjà générée")
    args = parser.parse_args()
    try:
        if args.point is None:
            generate(args)
        else:
            surface = read_json(args.donnees)["surface"]
            result = sample_surface(surface, *args.point)
            print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
