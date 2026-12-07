"""Download the INSPQ 2022 canopy GeoTIFF tiles into data/canopy_cover/.

Usage: python src/download/canopy.py

Only the tiles overlapping the aerial imagery downloaded by
download/imagery.py are kept; the others are useless for the analysis. Tiles
already on disk are skipped, so the script can be re-run at any time and picks
up where it left off after an interruption.
"""
import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import rasterio
import requests
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from common import DATA_DIR
from download.imagery import city_boundary, city_tiles

CANOPY_DIR = DATA_DIR / "canopy_cover"

# One GeoTIFF per 1:20 000 map sheet. This CSV (from the "Canopée des six RMR
# du Québec" dataset on Données Québec) lists the download URL of every sheet
# and the RMR it belongs to.
CANOPY_INDEX_URL = (
    "https://www.donneesquebec.ca/recherche/dataset/"
    "b90d077d-5df7-47b1-90c7-00c323ac25a4/resource/"
    "6c33d647-a577-47d7-9258-78d41089651e/download/index_20k_rmr_canopee.csv"
)
# RMRs to download: Québec, Montréal, Gatineau, Saguenay, Sherbrooke,
# Trois-Rivières. Use None to download all six (about 5.2 GB in total).
CANOPY_RMRS = {"Québec"}


def imagery_coverage(session):
    """Return the area covered by the aerial imagery tiles, in WGS 84."""
    return unary_union([t["geometry"] for t in city_tiles(session, city_boundary(session))])


def footprint(url):
    """Return the footprint of a remote GeoTIFF in WGS 84, reading only its header."""
    with rasterio.open(url) as src:
        return shape(transform_geom(src.crs, "EPSG:4326", mapping(box(*src.bounds))))


def download_canopy_tiles(rmrs=CANOPY_RMRS, dest=CANOPY_DIR):
    """Download the canopy tiles of the given RMRs that overlap the aerial imagery."""
    session = requests.Session()
    response = session.get(CANOPY_INDEX_URL, timeout=60)
    response.raise_for_status()
    tiles = [row for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig")))
             if rmrs is None or row["rmr"] in rmrs]
    # The index footprints of the imagery tiles are only accurate to a few tens
    # of metres; shrink the coverage by ~50 m so that canopy tiles merely
    # touching the imagery along an edge are not downloaded.
    coverage = imagery_coverage(session).buffer(-0.0005)
    print(f"Checking which of the {len(tiles)} canopy tiles overlap the aerial imagery...")
    tiles = [t for t in tiles if footprint(t["url"]).intersects(coverage)]
    print(f"{len(tiles)} canopy tiles overlap the aerial imagery")
    dest.mkdir(parents=True, exist_ok=True)

    for i, tile in enumerate(tiles, 1):
        path = dest / f"{tile['tile_name']}.tif"
        label = f"[{i}/{len(tiles)}] {path.name} ({tile['rmr']}, {tile['nom_bdtq']})"
        # Files are only renamed to .tif once fully written, so an existing
        # .tif is always a complete download.
        if path.exists():
            print(f"{label}: already downloaded, skipping")
            continue
        with session.get(tile["url"], stream=True, timeout=60) as r:
            r.raise_for_status()
            size = int(r.headers.get("Content-Length", 0))
            print(f"{label}: downloading {size / 1e6:.1f} MB")
            tmp = path.with_suffix(".tif.part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.replace(path)


if __name__ == "__main__":
    download_canopy_tiles()
