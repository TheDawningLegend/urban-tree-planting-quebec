"""Measure how well the land cover labels line up with the aerial imagery.

Usage: python src/dataset/check_alignment.py [flight]   (a key of FLIGHTS, default 2021_CMQ)

On a sample of aerial tiles of the flight, compares the greenness of the image with the
vegetation of its land cover year (read the same way as in prepare_dataset.py)
at the full imagery resolution, and finds the shift that best matches them. Tiles that
are almost all vegetation or have almost none give no usable match and are
left out.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window

from common import FLIGHTS, IGNORE, land_cover_path
from dataset.prepare_dataset import labels_on_grid

SAMPLE = 40         # number of tiles to check
WINDOW = 2048       # size of the checked area at the centre of each tile, in pixels
MAX_SHIFT = 40      # largest shift searched, in pixels
MIN_SCORE = 0.4     # correlation below which a tile gives no usable match
TOLERANCE = 0.25    # largest acceptable offset in metres (half a 0.5 m dataset pixel)

# 1 for the land cover codes of vegetation (tree, low vegetation, hedge), else 0.
VEGETATION = np.zeros(256, dtype=np.uint8)
VEGETATION[[3, 12, 15]] = 1
VEGETATION[IGNORE] = IGNORE


def best_shift(image, labels):
    """Return (rows, cols, score): how to move `labels` to best match `image`."""
    a = (image - image.mean()) / (image.std() + 1e-9)
    b = (labels - labels.mean()) / (labels.std() + 1e-9)
    corr = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    corr = np.roll(corr, (MAX_SHIFT, MAX_SHIFT), (0, 1))[:2 * MAX_SHIFT + 1, :2 * MAX_SHIFT + 1]
    row, col = np.unravel_index(corr.argmax(), corr.shape)
    return row - MAX_SHIFT, col - MAX_SHIFT, corr.max() / a.size


def tile_offset(path, land_cover):
    """Return (east, north, score): metres to move the labels by to match the image."""
    with rasterio.open(path) as src:
        window = Window((src.width - WINDOW) // 2, (src.height - WINDOW) // 2, WINDOW, WINDOW)
        red, green, blue = src.read([1, 2, 3], window=window).astype(np.float32)
        transform, crs = src.window_transform(window), src.crs
    vegetation = labels_on_grid(land_cover, crs, transform, (WINDOW, WINDOW),
                                lookup=VEGETATION, resampling=Resampling.nearest)
    greenness = 2 * green - red - blue
    rows, cols, score = best_shift(greenness, (vegetation == 1).astype(np.float32))
    return cols * transform.a, rows * transform.e, score


def check_alignment(flight="2021_CMQ", seed=0):
    paths = sorted(FLIGHTS[flight]["dir"].glob("*.tif"))
    paths = random.Random(seed).sample(paths, min(SAMPLE, len(paths)))
    offsets = []
    with rasterio.open(land_cover_path(FLIGHTS[flight]["land_cover"])) as land_cover:
        for path in paths:
            east, north, score = tile_offset(path, land_cover)
            usable = score >= MIN_SCORE
            if usable:
                offsets.append((east, north))
            print(f"{path.name}: {east:+.2f} m east, {north:+.2f} m north "
                  f"(score {score:.2f}{'' if usable else ', not usable'})")
    if not offsets:
        raise SystemExit("No tile gave a usable match.")
    east, north = np.median(offsets, axis=0)
    print(f"Median offset over {len(offsets)} usable tiles: {east:+.2f} m east, {north:+.2f} m north")
    if max(abs(east), abs(north)) > TOLERANCE:
        raise SystemExit(f"Labels are misaligned by more than {TOLERANCE} m.")
    print("Labels and imagery are aligned.")


if __name__ == "__main__":
    check_alignment(*sys.argv[1:])
