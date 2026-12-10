"""Préparer un réseau de voies carrossables à partir des données de la Ville de Québec."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import unicodedata

from shapely import make_valid, union_all
from shapely.geometry import shape
from shapely.prepared import prep


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "pm25"
SOURCE = {"name": "Ville de Québec · Voies publiques", "url": "https://www.donneesquebec.ca/recherche/dataset/vque_18",
          "license": "CC BY 4.0"}
VEHICULAR_TYPES = {"Tronçon", "Rampe", "Chaussée désignée", "Autre (rue privée)"}
EXCLUDED_PREFIXES = ("bande cyclable", "piste", "sentier", "lien pietonnier", "trottoir", "escalier", "passerelle", "stationnement")
MAJOR_CLASSES = {"Autoroute", "Artère principale", "Artère secondaire", "Collecteur principal", "Collecteur secondaire"}


def normalize(value):
    ascii_text = unicodedata.normalize("NFKD", value or "").encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text.lower()))


def lines(geometry):
    if geometry.geom_type == "LineString" and not geometry.is_empty:
        yield geometry
    elif geometry.geom_type in {"MultiLineString", "GeometryCollection"}:
        for member in geometry.geoms:
            yield from lines(member)


def road_name(properties):
    full = (properties.get("NOM_TOPOGRAPHIE") or "").strip()
    direction = (properties.get("DIRECTION") or "").strip()
    if direction and full.casefold().endswith(" " + direction.casefold()):
        full = full[:-(len(direction) + 1)]
    return full


def prepare(road_file, boundary_file, output):
    road_data = json.loads(road_file.read_text(encoding="utf-8-sig"))
    boundary_data = json.loads(boundary_file.read_text(encoding="utf-8-sig"))
    municipal = union_all([make_valid(shape(feature["geometry"])) for feature in boundary_data["features"]])
    municipal_index = prep(municipal)
    groups = defaultdict(list)
    for feature in road_data["features"]:
        props = feature["properties"]
        name = road_name(props)
        generic = normalize(props.get("GENERIQUE"))
        if props.get("TYPE") not in VEHICULAR_TYPES:
            continue
        if generic.startswith(EXCLUDED_PREFIXES) or normalize(name).startswith(EXCLUDED_PREFIXES):
            continue
        segment_id = str(props.get("SEGMENT") or props["ID"])
        key = normalize(name) if name else f"unnamed:{segment_id}"
        geometry = shape(feature["geometry"])
        if not municipal_index.covers(geometry):
            if not municipal_index.intersects(geometry):
                continue
            geometry = municipal.intersection(geometry)
        is_connector = generic in {"bretelle", "rampe"} or props.get("TYPE") == "Rampe"
        geometry = geometry.simplify(0.000009, preserve_topology=True)
        for line in lines(geometry):
            coords = list(dict.fromkeys((round(lon, 6), round(lat, 6)) for lon, lat in line.coords))
            if len(coords) >= 2:
                groups[key].append((name, coords, props.get("CLASSIFICATION_ROUTIERE") or "", segment_id, is_connector))

    features = []
    for road_id, (key, segments) in enumerate(sorted(groups.items()), start=1):
        name = segments[0][0]
        data = {"layer": "road", "road_id": road_id, "road_name": name or f"Voie sans nom {key.partition(':')[2]}",
                "named": bool(name), "major_segments": [i for i, row in enumerate(segments) if row[2] in MAJOR_CLASSES and not row[4]],
                "classes": sorted({row[2] for row in segments if row[2]}), "segment_ids": [row[3] for row in segments]}
        features.append({"type": "Feature", "properties": data,
                         "geometry": {"type": "MultiLineString", "coordinates": [row[1] for row in segments]}})

    result = {"type": "FeatureCollection", "features": features, "source": SOURCE}
    payload = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(f"{len(features)} groupes de voies, {sum(len(items) for items in groups.values())} lignes et {output.stat().st_size} octets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voirie", type=Path, default=DATA / "_voies_source.geojson")
    parser.add_argument("--limites", type=Path, default=DATA / "_arrondissements_source.geojson")
    parser.add_argument("--sortie", type=Path, default=Path(__file__).with_name("voirie_quebec.geojson.gz"))
    args = parser.parse_args()
    prepare(args.voirie, args.limites, args.sortie)


if __name__ == "__main__":
    main()
