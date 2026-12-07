"""Download the CMQuébec AI land cover raster into data/land_cover/.

Usage: python src/download/land_cover.py

The raster (12 cm, whole Communauté métropolitaine de Québec) is published on
Données Québec under CC-BY-NC-SA 4.0 and is used as training labels. Pixel
values (from the dataset's metadata):
    1 building, 3 tree, 4 vehicle, 5 miscellaneous objects, 6 water,
    7 pool, 8 mineral surface (gravel, bare soil, rock), 11 impervious surface
    (asphalt, concrete, pavers), 12 low vegetation (grass, shrubs), 15 hedge

The archive is downloaded, extracted, then deleted. Files already on disk are
skipped, so the script can be re-run at any time and picks up where it left
off after an interruption.
"""
import shutil
import zipfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import requests

from common import LAND_COVER_DIR

# 2021 matches the aerial imagery. A 2024 version is also published
# (cmquebec_couverturesol_v2_2024.zip).
LAND_COVER_URL = ("https://donnees.cmquebec.qc.ca/donneesqc/DonneesQuebec/"
                  "cmquebec_couverturesol_v2_2021.zip")


def download(session, url, path):
    """Download `url` to `path`, renaming it only once complete."""
    tmp = path.with_name(path.name + ".part")
    with session.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.replace(path)


def download_land_cover(url=LAND_COVER_URL, dest=LAND_COVER_DIR):
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / Path(url).name
    raster = dest / f"{Path(url).stem}.tif"
    # The archive is only deleted once everything is extracted.
    if raster.exists() and not archive.exists():
        print(f"{raster.name}: already downloaded, skipping")
        return
    session = requests.Session()

    if not archive.exists():
        size = int(session.head(url, timeout=60).headers.get("Content-Length", 0))
        free = shutil.disk_usage(dest).free
        print(f"Downloading {archive.name} ({size / 1e9:.1f} GB, {free / 1e9:.1f} GB free)")
        # The extracted files take about 3.5 times the size of the archive.
        if 4.5 * size > free:
            raise SystemExit("Not enough disk space to download and extract the land cover.")
        download(session, url, archive)

    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            if member.is_dir():
                continue
            path = dest / Path(member.filename).name
            if path.exists():
                print(f"{path.name}: already extracted, skipping")
                continue
            print(f"{path.name}: extracting {member.file_size / 1e9:.1f} GB")
            tmp = path.with_name(path.name + ".part")
            with z.open(member) as src, open(tmp, "wb") as f:
                shutil.copyfileobj(src, f, length=1 << 20)
            tmp.replace(path)
    archive.unlink()


if __name__ == "__main__":
    download_land_cover()
