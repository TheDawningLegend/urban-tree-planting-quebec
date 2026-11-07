"""Download the INSPQ 2022 canopy GeoTIFF tiles into data/canopy_cover/.

Usage: python src/download_canopy.py

Tiles already on disk are skipped, so the script can be re-run at any time
and picks up where it left off after an interruption.
"""
import csv
import io
from pathlib import Path

import requests

CANOPY_DIR = Path(__file__).resolve().parent.parent / "data" / "canopy_cover"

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


def download_canopy_tiles(rmrs=CANOPY_RMRS, dest=CANOPY_DIR):
    """Download the canopy tiles of the given RMRs into `dest`, skipping existing ones."""
    session = requests.Session()
    response = session.get(CANOPY_INDEX_URL, timeout=60)
    response.raise_for_status()
    tiles = [row for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig")))
             if rmrs is None or row["rmr"] in rmrs]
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
