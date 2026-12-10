"""Écrire les cartes interactives et leurs exports GeoJSON versionnés."""

import base64
import gzip
import json
import sys
from pathlib import Path


V3 = Path(__file__).resolve().parent
V2 = V3.with_name("v2.2T")
ROOT = V3.parents[1]
FIGURES = ROOT / "figures"
sys.path.insert(0, str(V2))

from generer_carte_v2 import spatial_export, write_gzip, write_text_atomic


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        return json.load(stream)


def output_paths(version, directory):
    return (FIGURES / f"carte_pm25_quebec_v{version}.html",
            FIGURES / f"donnees_pm25_quebec_v{version}.geojson.gz",
            directory / f"resultats_v{version}.json")


def check_outputs(outputs, inputs, version):
    v1 = {FIGURES / name for name in ("carte_capteurs.html", "carte_pm25_quebec.html", "rapport_pm25_quebec.pdf")}
    protected = v1 | set(inputs)
    for number, directory in ((2, V2), (3, V3), (4, V3.with_name("v4.T"))):
        if number != version:
            protected.update(output_paths(number, directory))
            protected.add(FIGURES / f"rapport_pm25_quebec_v{number}.pdf")
    requested = {path.resolve() for path in outputs}
    if len(requested) != len(outputs) or requested & {path.resolve() for path in protected if path}:
        raise ValueError("Les chemins de sortie doivent être distincts des entrées et des autres cartes versionnées.")


def write_outputs(data, version, paths):
    map_path, geojson_path, stats_path = paths
    vendor = V2 / "vendor"
    template = (V3 / "carte_modele.html").read_text(encoding="utf-8")
    license_text = (vendor / "leaflet.LICENSE").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    replacements = {
        "__V22_LEAFLET_CSS__": (vendor / "leaflet.css").read_text(encoding="utf-8"),
        "__V22_LEAFLET_JS__": f"/*\n{license_text}\n*/\n" + (vendor / "leaflet.js").read_text(encoding="utf-8"),
        "__V22_DATA__": base64.b64encode(gzip.compress(payload, compresslevel=6, mtime=0)).decode("ascii"),
        "__VERSION_PM25__": "V3" if version == 3 else "V4 · Préversion",
        "__DESCRIPTION_PM25__": "Industrie et estimation des petites routes" if version == 3 else "Raffinement des sous-zones éloignées",
    }
    for token, value in replacements.items():
        template = template.replace(token, value)

    export_data = data
    if "baseline_zones" in data:
        export_data = {**data, "zones": data["baseline_zones"]}
    export = spatial_export(export_data)
    export["name"] = f"pm25_quebec_v{version}"
    stats = data["stats"]
    export["metadata"].update({"version": version, "statut": "préversion" if version == 4 else "V3"})
    if "baseline_zones" in data:
        for feature in data["zones"]["features"]:
            props = feature["properties"]
            identifier = props.get("sous_sous_zone_id") or props.get("subzone_id") or props["zone_id"]
            export["features"].append({**feature, "id": f"sous_sous_zones:{identifier}",
                                       "properties": {**props, "couche": "sous_sous_zones", "annee": 2025}})
    for index, feature in enumerate(data.get("observed_industry", {}).get("features", []), start=1):
        export["features"].append({**feature, "id": f"industrie_observee:{index}",
                                   "properties": {**feature["properties"], "couche": "industrie_observee"}})
    write_gzip(geojson_path, export)
    write_text_atomic(stats_path, json.dumps(stats, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    write_text_atomic(map_path, template)
    print(f"{map_path}\n{geojson_path}\n{stats_path}")
