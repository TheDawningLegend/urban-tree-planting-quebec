"""Evaluate the trained model on aerial imagery from another flight.

Usage: python src/model/evaluate_other_imagery.py

Downloads a few tiles of the 2025 IEQM imagery (20 cm, another camera, year
and season than the 2021 imagery used for training) into
data/other_imagery/, resamples them onto the grid of the test tiles they
contain, and compares the predictions with the 2021 labels. The same areas
are also scored with the 2021 imagery: the difference shows how much worse
the model does on new imagery. Part of it comes from real changes between
2021 and 2025 (construction, growing trees), so it overestimates the loss.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.warp import transform_geom
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping, shape

from common import CLASSES, DATA_DIR, DATASET_DIR, IGNORE, tiles
from download.imagery import city_boundary, city_tiles
from download.land_cover import download
from model.evaluate import report
from model.predict import load_model, predict_image

OTHER_DIR = DATA_DIR / "other_imagery"
PROJECT = "2025_IEQM_ImageAeroportée_20cm"
# 3 km tiles that contain test tiles, chosen for a mix of dense city,
# suburbs, forest and river (about 0.86 GB each).
TILES = ["MOS_25_239-5192_20CM_F07", "MOS_25_233-5189_20CM_F07",
         "MOS_25_236-5180_20CM_F07", "MOS_25_251-5198_20CM_F07"]


def download_tiles(session):
    """Download TILES if missing; return their local paths."""
    OTHER_DIR.mkdir(parents=True, exist_ok=True)
    index = {t["NOM_FICHIER"]: t for t in city_tiles(session, city_boundary(session), PROJECT)}
    paths = []
    for name in TILES:
        path = OTHER_DIR / f"{name}.tif"
        if not path.exists():
            print(f"{path.name}: downloading {index[name]['TAILLE_FICHIER']}")
            download(session, index[name]["TELECHARGEMENT_FICHIER"], path)
        paths.append(path)
    return paths


def test_tiles_inside(path):
    """Names of the test tiles entirely covered by the image at `path`."""
    with rasterio.open(path) as src:
        footprint = box(*src.bounds)
        crs = src.crs
    names = []
    for name in tiles("test"):
        with rasterio.open(DATASET_DIR / "images" / name) as src:
            tile = shape(transform_geom(src.crs, crs, mapping(box(*src.bounds))))
        if footprint.contains(tile):
            names.append(name)
    return names


def add_confusion(confusion, labels, predicted, valid):
    n = len(CLASSES)
    confusion += np.bincount(labels[valid].astype(np.int64) * n + predicted[valid],
                             minlength=n * n).reshape(n, n)


def evaluate_other_imagery():
    paths = download_tiles(requests.Session())
    model, device = load_model()
    n = len(CLASSES)
    old, new = np.zeros((n, n), np.int64), np.zeros((n, n), np.int64)
    agreement = []
    for path in paths:
        with rasterio.open(path) as other:
            for name in test_tiles_inside(path):
                with rasterio.open(DATASET_DIR / "images" / name) as src:
                    image_2021, bounds, shape_ = src.read(), src.bounds, src.shape
                with rasterio.open(DATASET_DIR / "labels" / name) as src:
                    labels = src.read(1)
                # Bands 1-3 are red, green, blue (band 4 is infrared, unused).
                window = from_bounds(*bounds, other.transform)
                image_2025 = other.read([1, 2, 3], window=window, out_shape=(3, *shape_),
                                        resampling=Resampling.average)
                valid = ((labels != IGNORE) & image_2021.any(0) & image_2025.any(0))
                predicted_2021 = predict_image(model, device, image_2021)
                predicted_2025 = predict_image(model, device, image_2025)
                add_confusion(old, labels, predicted_2021, valid)
                add_confusion(new, labels, predicted_2025, valid)
                agreement.append((predicted_2021 == predicted_2025)[valid].mean())
                print(f"{path.stem} / {name}: 2021 and 2025 predictions agree on "
                      f"{agreement[-1]:.1%} of pixels")
    print(f"\n=== 2021 imagery (the training flight), {len(agreement)} test tiles ===")
    report(old)
    print(f"\n=== 2025 imagery, same tiles, compared with the 2021 labels ===")
    report(new)


if __name__ == "__main__":
    evaluate_other_imagery()
