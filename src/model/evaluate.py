"""Evaluate the trained model on whole tiles of a split of the dataset.

Usage: python src/model/evaluate.py [--split test|val|train] [--model best.pt]
                                    [--flights ...] [--tta] [--resolution 0.5]

Predicts every tile of the split and reports, for each class, the IoU, the
precision (share of the pixels predicted as the class that are right) and the
recall (share of the pixels of the class that are found), plus the confusion
matrix. The test tiles are never used during training, so their scores show
how the model does on new areas. Each flight is scored on its own; flights
labelled with the canopy (tree / NOT_TREE) only on the tree class.

--resolution simulates imagery coarser than RESOLUTION: each image is
averaged down to that pixel size, then interpolated back to RESOLUTION,
as coarser imagery would be resampled before prediction. --tta averages
the predictions of the 8 flips and rotations.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio
import torch

from common import (CLASS_NAMES, CLASSES, DATASET_DIR, FLIGHTS, IGNORE, MODELS_DIR, NOT_TREE,
                    RESOLUTION, tiles)
from model.predict import load_model, predict_image


def coarser(image, resolution):
    """`image` (RESOLUTION pixels) as if it came from imagery of `resolution` m resampled to RESOLUTION."""
    if resolution <= RESOLUTION:
        return image
    rows, cols = image.shape[1:]
    small = (round(rows * RESOLUTION / resolution), round(cols * RESOLUTION / resolution))
    x = torch.from_numpy(image).float()[None]
    x = torch.nn.functional.interpolate(x, size=small, mode="area")
    x = torch.nn.functional.interpolate(x, size=(rows, cols), mode="bilinear", align_corners=False)
    return x[0].round().clamp(0, 255).byte().numpy()


def confusion_matrix(names, model, device, tta=False, resolution=RESOLUTION):
    """Confusion matrix (labels x predictions) in pixels over the given tiles."""
    n = len(CLASSES)
    confusion = np.zeros((n, n), dtype=np.int64)
    for i, name in enumerate(names, 1):
        with rasterio.open(DATASET_DIR / "images" / name) as src:
            image = src.read()
        with rasterio.open(DATASET_DIR / "labels" / name) as src:
            labels = src.read(1)
        image = coarser(image, resolution)
        predicted = predict_image(model, device, image, tta)
        valid = (labels != IGNORE) & image.any(0)
        if (labels == NOT_TREE).any():
            # Tree / not tree only: count every other class as class 1.
            labels, predicted = np.minimum(labels, 1), np.minimum(predicted, 1)
        confusion += np.bincount(labels[valid].astype(np.int64) * n + predicted[valid],
                                 minlength=n * n).reshape(n, n)
        print(f"\r[{i}/{len(names)}] {name}", end="", flush=True)
    print()
    return confusion


def tree_report(confusion):
    """Print the tree scores of a confusion matrix of tree (0) / not tree (1) labels."""
    tree = confusion[:2, :2]
    hits = tree[0, 0]
    iou = hits / (tree[0].sum() + tree[:, 0].sum() - hits)
    print(f"tree IoU {iou:.3f}, precision {hits / tree[:, 0].sum():.3f}, "
          f"recall {hits / tree[0].sum():.3f}, pixel accuracy {np.trace(tree) / tree.sum():.3f}")
    return np.array([iou])


def report(confusion):
    """Print the scores of a confusion matrix; returns the IoU of each class."""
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
    return iou


def evaluate(split="test", model_file="best.pt", flights=tuple(FLIGHTS), tta=False,
             resolution=RESOLUTION):
    model, device = load_model(MODELS_DIR / model_file)
    summary = {}
    for flight in flights:
        # A held-out flight was never trained on, so all its tiles are new.
        held_out = FLIGHTS[flight].get("held_out")
        names = tiles(None if held_out else split, [flight])
        if not names:
            continue
        print(f"\n=== {model_file} on the {len(names)} {'held-out' if held_out else split} tiles of {flight}"
              f"{f' at {resolution} m' if resolution > RESOLUTION else ''}{' with TTA' if tta else ''} ===")
        confusion = confusion_matrix(names, model, device, tta, resolution)
        if "canopy_rmr" in FLIGHTS[flight]:
            summary[flight] = tree_report(confusion)
        else:
            summary[flight] = report(confusion)
    print("\nmIoU: " + ", ".join(f"{f} {iou.mean():.3f}{' (tree only)' if len(iou) == 1 else ''}"
                                for f, iou in summary.items()))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model on whole tiles.")
    parser.add_argument("--split", default="test", choices=["test", "val", "train"])
    parser.add_argument("--model", default="best.pt", help="model file name in data/models/")
    parser.add_argument("--flights", nargs="+", default=list(FLIGHTS), choices=list(FLIGHTS))
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--resolution", type=float, default=RESOLUTION)
    args = parser.parse_args()
    evaluate(args.split, args.model, args.flights, args.tta, args.resolution)
