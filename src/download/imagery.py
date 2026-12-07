"""Download the aerial orthomosaic tiles covering the Ville de Québec.

Usage: python src/download/imagery.py [flight]   (a key of FLIGHTS in common.py, default 2021_CMQ)

Tiles come from the Québec government imagery download portal
(https://imagerie-telechargement.portailcartographique.gouv.qc.ca/), whose
tile index is exposed as a GeoServer WFS. Only tiles that intersect the city
limits are downloaded. Tiles already on disk are skipped, so the script can be
re-run at any time and picks up where it left off after an interruption.
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import requests
from shapely.geometry import Polygon, box, shape
from shapely.ops import unary_union

from common import FLIGHTS

# Default imagery project (the PROJET field of the index): 2021 CMQ at 12 cm,
# the closest in time to the 2022 canopy data (550 tiles, ~110 GB). The 2025
# IEQM flight (20 cm, 86 tiles of 3 km, ~74 GB) is the other one in FLIGHTS;
# 2015_Decennal_30cm (JPEG2000 only) also covers the city.
PROJECT = FLIGHTS["2021_CMQ"]["project"]
FORMAT = "GEOTIFF"  # most projects are also published as JPEG2000

WFS_URL = ("https://servicesvecto3.mern.gouv.qc.ca/geoserver/"
           "Index_Telechargement_Imagerie_Orthorectifiee_Pub/wfs")
# Recent and historical orthomosaic indexes; a project lives in one of them.
INDEX_LAYERS = [
    "Index_Telechargement_Imagerie_Orthorectifiee_Pub:IndexTelechargementOrthomosaiqueOrthophotographieRecente",
    "Index_Telechargement_Imagerie_Orthorectifiee_Pub:IndexTelechargementOrthomosaiqueHistorique",
]
# Boroughs of the Ville de Québec (Données Québec); their union is the city.
CITY_BOROUGHS_URL = (
    "https://www.donneesquebec.ca/recherche/dataset/"
    "5ddf584d-b73d-4cd7-b203-28c3b5364d66/resource/"
    "5c5671d1-802f-4fa4-8c18-ebd3ce3d373b/download/vdq-arrondissement.geojson"
)


def city_boundary(session):
    """Return the Ville de Québec limits as a shapely geometry in WGS 84.

    The boroughs leave holes where other territories are enclaved in the city
    (L'Ancienne-Lorette, Wendake). Those holes are filled so the imagery is
    continuous; otherwise tiles lying entirely inside them are skipped.
    """
    response = session.get(CITY_BOROUGHS_URL, timeout=60)
    response.raise_for_status()
    city = unary_union([shape(f["geometry"]) for f in response.json()["features"]])
    return unary_union([Polygon(p.exterior) for p in getattr(city, "geoms", [city])])


def city_tiles(session, city, project=PROJECT, file_format=FORMAT):
    """Return the index properties of every tile of `project` intersecting `city`.

    Each tile also gets a 'geometry' key: its footprint as a shapely geometry in WGS 84.
    """
    bbox = ",".join(map(str, city.bounds))
    tiles = []
    for layer in INDEX_LAYERS:
        response = session.get(WFS_URL, timeout=120, params={
            "service": "WFS", "version": "2.0.0", "request": "GetFeature",
            "typeNames": layer, "outputFormat": "application/json", "srsName": "EPSG:4326",
            "CQL_FILTER": f"PROJET='{project}' AND FORMAT='{file_format}' "
                          f"AND BBOX(SHAPE_S,{bbox},'EPSG:4326')",
        })
        response.raise_for_status()
        result = response.json()
        if result["numberMatched"] != len(result["features"]):
            raise RuntimeError(f"{layer}: server returned only part of the tiles")
        for feature in result["features"]:
            geometry = shape(feature["geometry"])
            if geometry.intersects(city):
                tiles.append({**feature["properties"], "geometry": geometry})
    return sorted(tiles, key=lambda t: t["NOM_FICHIER"])


def size_mb(tile):
    """Approximate tile size in MB, from the index's 'TAILLE_FICHIER' (e.g. '199 Mo')."""
    return float(tile["TAILLE_FICHIER"].split()[0].replace(",", "."))


def flight_tiles(session, flight):
    """Index properties of the tiles of `flight` (a key of FLIGHTS) to download.

    Tiles intersecting the city, or the flight's 'area' (lon/lat bounds) and
    'locations' (the tile names without MOS_yy_ and the resolution and zone) when it has them.
    """
    info = FLIGHTS[flight]
    area = box(*info["area"]) if "area" in info else city_boundary(session)
    tiles = city_tiles(session, area, info["project"], info.get("format", FORMAT))
    if "locations" in info:
        # MOS_20_248-5360_20CM_F07 -> 248-5360, MOS_18_21E05_NO_20CM_F07 -> 21E05_NO
        tiles = [t for t in tiles if "_".join(t["NOM_FICHIER"].split("_")[2:-2]) in info["locations"]]
    return tiles


def download_imagery(flight="2021_CMQ"):
    project, dest = FLIGHTS[flight]["project"], FLIGHTS[flight]["dir"]
    session = requests.Session()
    tiles = flight_tiles(session, flight)
    if not tiles:
        raise SystemExit(f"No {FORMAT} tiles of project {project!r} intersect the city.")
    dest.mkdir(parents=True, exist_ok=True)

    def path_of(tile):
        return dest / Path(tile["TELECHARGEMENT_FICHIER"]).name

    missing = [t for t in tiles if not path_of(t).exists()]
    needed_gb = sum(size_mb(t) for t in missing) / 1000
    free_gb = shutil.disk_usage(dest).free / 1e9
    print(f"{project}: {len(tiles)} tiles to get, {len(missing)} to download "
          f"(~{needed_gb:.1f} GB, {free_gb:.1f} GB free)")
    if needed_gb > free_gb:
        raise SystemExit("Not enough disk space; free some space or choose another flight.")

    for i, tile in enumerate(tiles, 1):
        path = path_of(tile)
        label = f"[{i}/{len(tiles)}] {path.name}"
        # Files are only renamed to their final name once fully written, so
        # an existing file is always a complete download.
        if path.exists():
            print(f"{label}: already downloaded, skipping")
            continue
        print(f"{label}: downloading {tile['TAILLE_FICHIER']}")
        tmp = path.with_name(path.name + ".part")
        with session.get(tile["TELECHARGEMENT_FICHIER"], stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.replace(path)


if __name__ == "__main__":
    download_imagery(*sys.argv[1:])
