"""Download the 1 km squares of a flight served only by a web map service (WMS).

Usage: python src/download/wms.py [flight]   (a key of FLIGHTS with a 'wms' layer, default 2018_SHE)

The provincial forest inventory imagery (CC BY 4.0) is also served by the
Québec government WMS. Each square of the flight's 'grid_of' flight (already
in data/dataset/) is fetched on the same grid as a lossless PNG and saved as a
GeoTIFF. Squares already on disk are skipped.
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio
import requests
from PIL import Image

from common import DATASET_DIR, FLIGHTS, tiles

WMS_URL = ("https://servicesmatriciels.mern.gouv.qc.ca/erdas-iws/ogc/wms/"
           "Imagerie_Aeroportee_Forestiere_Historique")


def download_squares(flight="2018_SHE"):
    info = FLIGHTS[flight]
    dest = info["dir"]
    dest.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    names = tiles(None, [info["grid_of"]])
    for i, name in enumerate(names, 1):
        path = dest / f"{flight}_{name.rsplit('_', 1)[1]}"
        if path.exists():
            continue
        with rasterio.open(DATASET_DIR / "images" / name) as square:
            profile, (left, bottom, right, top) = square.profile, square.bounds
        response = session.get(WMS_URL, timeout=120, params={
            "SERVICE": "WMS", "VERSION": "1.1.1", "REQUEST": "GetMap", "LAYERS": info["wms"],
            "STYLES": "", "SRS": profile["crs"].to_string(), "BBOX": f"{left},{bottom},{right},{top}",
            "WIDTH": profile["width"], "HEIGHT": profile["height"], "FORMAT": "image/png"})
        response.raise_for_status()
        image = np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB")).transpose(2, 0, 1)
        assert image.shape[1:] == (profile["height"], profile["width"]), image.shape
        profile.update(count=3, dtype="uint8", compress="deflate", nodata=None)
        tmp = path.with_name(path.name + ".part")
        with rasterio.open(tmp, "w", **profile) as out:
            out.write(image)
        tmp.replace(path)
        print(f"[{i}/{len(names)}] {path.name}")


if __name__ == "__main__":
    download_squares(*sys.argv[1:])
