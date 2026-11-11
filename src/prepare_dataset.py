"""Build the training dataset: aerial images and land cover labels on the same grid.

Usage: python src/prepare_dataset.py

For every aerial tile in data/aerial_imagery/, writes to data/dataset/:
    images/<tile>.tif  RGB image resampled to RESOLUTION (average)
    labels/<tile>.tif  land cover grouped into CLASSES, on the exact same grid

The labels are reprojected onto each aerial tile's own grid, so the images
keep their CRS and no huge merged raster is needed. Pixels without imagery or
without land cover are labelled IGNORE. Tiles already on disk are skipped, so
the script can be re-run at any time and picks up where it left off.
"""
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import from_bounds

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AERIAL_DIR = DATA_DIR / "aerial_imagery"
LAND_COVER_PATH = DATA_DIR / "land_cover" / "cmquebec_couverturesol_v2_2021.tif"
DATASET_DIR = DATA_DIR / "dataset"

# Pixel size in metres. Coarser than the 12 cm source so that the model can
# also run on other imagery (often 20 cm), and the dataset stays small.
RESOLUTION = 0.5

# Training classes, as {class: CMQuébec land cover codes} (see download_land_cover.py).
CLASSES = {
    0: [3, 15],              # tree: tree, hedge
    1: [8, 12],              # plantable: mineral surface, low vegetation
    2: [1, 4, 5, 7, 11],     # not plantable: building, vehicle, objects, pool, impervious
    3: [6],                  # water
}
IGNORE = 255  # no imagery, no land cover, or unknown code

LOOKUP = np.full(256, IGNORE, dtype=np.uint8)
for cls, codes in CLASSES.items():
    LOOKUP[codes] = cls


def tile_grid(src):
    """Return the transform and shape of `src` resampled to RESOLUTION."""
    shape = (round((src.bounds.top - src.bounds.bottom) / RESOLUTION),
             round((src.bounds.right - src.bounds.left) / RESOLUTION))
    return from_origin(src.bounds.left, src.bounds.top, RESOLUTION, RESOLUTION), shape


def labels_on_grid(land_cover, crs, transform, shape, lookup=LOOKUP,
                   resampling=Resampling.mode):
    """Land cover grouped with `lookup` (CLASSES by default) and resampled onto a grid in `crs`.

    The land cover is tagged EPSG:32187 (NAD83 / MTM 7), but its coordinates
    are really NAD83(CSRS) like the aerial imagery: converting between the two
    datums moves it ~1 m south of the imagery (see check_alignment.py). Its
    coordinates are therefore used as is, as if they were already in `crs`.
    """
    left, top = transform.c, transform.f
    right, bottom = left + shape[1] * transform.a, top + shape[0] * transform.e
    # Read the source area covering the grid, with a margin for the resampling.
    margin = 10 * transform.a
    window = from_bounds(left - margin, bottom - margin, right + margin, top + margin,
                         land_cover.transform).round_offsets().round_lengths()
    codes = land_cover.read(1, window=window, boundless=True, fill_value=IGNORE)
    # Group before resampling, so e.g. a mix of building and asphalt stays not plantable.
    classes = lookup[codes]
    out = np.full(shape, IGNORE, dtype=np.uint8)
    reproject(classes, out, src_transform=land_cover.window_transform(window),
              src_crs=crs, src_nodata=IGNORE, dst_transform=transform,
              dst_crs=crs, dst_nodata=IGNORE, resampling=resampling)
    return out


def write(path, data, profile):
    """Write `data` (bands, rows, cols) to `path`, renaming it only once complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with rasterio.open(tmp, "w", driver="GTiff", **profile) as dst:
        dst.write(data)
    tmp.replace(path)


def prepare_tile(aerial_path, land_cover, dest=DATASET_DIR):
    image_path = dest / "images" / aerial_path.name
    label_path = dest / "labels" / aerial_path.name
    if image_path.exists() and label_path.exists():
        return False
    # Each file is only (re)built if missing, e.g. delete labels/ to rebuild only the labels.
    with rasterio.open(image_path if image_path.exists() else aerial_path) as src:
        transform, shape = tile_grid(src)
        image = src.read([1, 2, 3], out_shape=(3, *shape), resampling=Resampling.average)
        crs = src.crs
    profile = dict(crs=crs, transform=transform, width=shape[1], height=shape[0],
                   dtype="uint8", compress="deflate", tiled=True)
    if not image_path.exists():
        write(image_path, image, dict(profile, count=3, nodata=0, photometric="RGB"))

    labels = labels_on_grid(land_cover, crs, transform, shape)
    labels[(image == 0).all(axis=0)] = IGNORE  # aerial NoData is black
    write(label_path, labels[np.newaxis], dict(profile, count=1, nodata=IGNORE))
    return True


def prepare_dataset(dest=DATASET_DIR):
    paths = sorted(AERIAL_DIR.glob("*.tif"))
    counts = np.zeros(256, dtype=np.int64)
    with rasterio.open(LAND_COVER_PATH) as land_cover:
        for i, path in enumerate(paths, 1):
            done = not prepare_tile(path, land_cover, dest)
            print(f"[{i}/{len(paths)}] {path.name}: {'already done' if done else 'done'}")
            with rasterio.open(dest / "labels" / path.name) as labels:
                counts += np.bincount(labels.read(1).ravel(), minlength=256)
    total = counts.sum()
    print(f"Label share over {len(paths)} tiles:")
    for cls, name in zip(CLASSES, ["tree", "plantable", "not plantable", "water"]):
        print(f"  {name:14} {counts[cls] / total:6.1%}")
    print(f"  {'ignored':14} {counts[IGNORE] / total:6.1%}")


if __name__ == "__main__":
    prepare_dataset()
