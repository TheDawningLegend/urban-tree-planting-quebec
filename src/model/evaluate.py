"""Evaluate the trained model on whole tiles of a split of the dataset.

Usage: python src/model/evaluate.py [test|val|train]   (default: test)

Predicts every tile of the split and reports, for each class, the IoU, the
precision (share of the pixels predicted as the class that are right) and the
recall (share of the pixels of the class that are found), plus the confusion
matrix. The test tiles are never used during training, so their scores show
how the model does on new areas.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio

from common import CLASS_NAMES, CLASSES, DATASET_DIR, IGNORE, tiles
from model.predict import load_model, predict_image


def confusion_matrix(names, model, device):
    """Confusion matrix (labels x predictions) in pixels over the given tiles."""
    n = len(CLASSES)
    confusion = np.zeros((n, n), dtype=np.int64)
    for i, name in enumerate(names, 1):
        with rasterio.open(DATASET_DIR / "images" / name) as src:
            image = src.read()
        with rasterio.open(DATASET_DIR / "labels" / name) as src:
            labels = src.read(1)
        predicted = predict_image(model, device, image)
        valid = labels != IGNORE
        confusion += np.bincount(labels[valid].astype(np.int64) * n + predicted[valid],
                                 minlength=n * n).reshape(n, n)
        print(f"\r[{i}/{len(names)}] {name}", end="", flush=True)
    print()
    return confusion


def report(confusion):
    hits = np.diag(confusion)
    iou = hits / (confusion.sum(0) + confusion.sum(1) - hits)
    precision, recall = hits / confusion.sum(0), hits / confusion.sum(1)
    print(f"{'class':>14}  {'IoU':>6}  {'precision':>9}  {'recall':>6}")
    for name, i, p, r in zip(CLASS_NAMES, iou, precision, recall):
        print(f"{name:>14}  {i:6.3f}  {p:9.3f}  {r:6.3f}")
    print(f"{'mean':>14}  {iou.mean():6.3f}   pixel accuracy {hits.sum() / confusion.sum():.3f}")
    print("\nConfusion matrix (rows: labels, columns: predictions, % of each label):")
    print(" " * 15 + "".join(f"{name:>14}" for name in CLASS_NAMES))
    for name, row in zip(CLASS_NAMES, confusion):
        print(f"{name:>14} " + "".join(f"{v:13.1%} " for v in row / row.sum()))


def evaluate(split="test"):
    model, device = load_model()
    names = tiles(split)
    print(f"Evaluating on the {len(names)} {split} tiles")
    report(confusion_matrix(names, model, device))


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
