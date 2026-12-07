"""Evaluate the trained model on aerial imagery from another flight.

Usage: python src/model/evaluate_other_imagery.py [model file in data/models/]   (default: best.pt)

Downloads a few tiles of the 2025 IEQM imagery (20 cm, another camera, year
and season than the 2021 imagery used for training) into
data/aerial_imagery_2025/, resamples them onto the grid of the test tiles
they contain, and scores the predictions three ways:
    2021 imagery against the 2021 labels (the training flight)
    2025 imagery against the 2021 labels (real changes since 2021 count as errors)
    2025 imagery against the 2024 labels (the real gap with the training flight)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio
import requests
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping, shape

from common import CLASSES, DATASET_DIR, FLIGHTS, IGNORE, MODELS_DIR, land_cover_path, tiles
from dataset.prepare_dataset import labels_on_grid, osm_areas, read_flight, split_minerals
from download.imagery import city_boundary, city_tiles
from download.land_cover import download
from model.evaluate import report
from model.predict import load_model, predict_image

FLIGHT = "2025_IEQM"
OTHER_DIR = FLIGHTS[FLIGHT]["dir"]
PROJECT = FLIGHTS[FLIGHT]["project"]
# 3 km tiles that contain test tiles, chosen for a mix of dense city,
# suburbs, forest and river (about 0.86 GB each).
TILES = ["MOS_25_239-5192_20CM_F07", "MOS_25_233-5189_20CM_F07",
         "MOS_25_236-5180_20CM_F07", "MOS_25_251-5198_20CM_F07"]


def download_tiles(session):
    """Download TILES if missing; return their local paths."""
    OTHER_DIR.mkdir(parents=True, exist_ok=True)
    paths = [OTHER_DIR / f"{name}.tif" for name in TILES]
    if all(p.exists() for p in paths):
        return paths
    index = {t["NOM_FICHIER"]: t for t in city_tiles(session, city_boundary(session), PROJECT)}
    for name, path in zip(TILES, paths):
        if not path.exists():
            print(f"{path.name}: downloading {index[name]['TAILLE_FICHIER']}")
            download(session, index[name]["TELECHARGEMENT_FICHIER"], path)
    return paths


def test_tiles_inside(path):
    """Names of the 2021 test tiles entirely covered by the image at `path`."""
    with rasterio.open(path) as src:
        footprint = box(*src.bounds)
        crs = src.crs
    names = []
    for name in tiles("test", flights=["2021_CMQ"]):
        with rasterio.open(DATASET_DIR / "images" / name) as src:
            tile = shape(transform_geom(src.crs, crs, mapping(box(*src.bounds))))
        if footprint.contains(tile):
            names.append(name)
    return names


def add_confusion(confusion, labels, predicted, valid):
    n = len(CLASSES)
    confusion += np.bincount(labels[valid].astype(np.int64) * n + predicted[valid],
                             minlength=n * n).reshape(n, n)


def evaluate_other_imagery(model_file="best.pt"):
    paths = download_tiles(requests.Session())
    model, device = load_model(MODELS_DIR / model_file)
    osm = osm_areas()
    n = len(CLASSES)
    scores = {key: np.zeros((n, n), np.int64) for key in ("2021", "2025 / 2021", "2025 / 2024")}
    with rasterio.open(land_cover_path(FLIGHTS[FLIGHT]["land_cover"])) as land_cover:
        for path in paths:
            with rasterio.open(path) as src:
                sources = {path: src.bounds}
            for name in test_tiles_inside(path):
                with rasterio.open(DATASET_DIR / "images" / name) as src:
                    image_2021, bounds, crs, transform = src.read(), src.bounds, src.crs, src.transform
                with rasterio.open(DATASET_DIR / "labels" / name) as src:
                    labels_2021 = src.read(1)
                shape_ = labels_2021.shape
                image_2025 = read_flight(sources, bounds, shape_, FLIGHTS[FLIGHT].get("offset"))
                labels_2024 = split_minerals(labels_on_grid(land_cover, crs, transform, shape_),
                                             osm, crs, transform)
                valid = image_2021.any(0) & image_2025.any(0)
                predicted_2021 = predict_image(model, device, image_2021)
                predicted_2025 = predict_image(model, device, image_2025)
                add_confusion(scores["2021"], labels_2021, predicted_2021,
                              valid & (labels_2021 != IGNORE))
                add_confusion(scores["2025 / 2021"], labels_2021, predicted_2025,
                              valid & (labels_2021 != IGNORE))
                add_confusion(scores["2025 / 2024"], labels_2024, predicted_2025,
                              valid & (labels_2024 != IGNORE))
                print(f"{path.stem} / {name}")
    print("\n=== 2021 imagery against the 2021 labels ===")
    report(scores["2021"])
    print("\n=== 2025 imagery against the 2021 labels ===")
    report(scores["2025 / 2021"])
    print("\n=== 2025 imagery against the 2024 labels ===")
    report(scores["2025 / 2024"])


if __name__ == "__main__":
    evaluate_other_imagery(*sys.argv[1:])
