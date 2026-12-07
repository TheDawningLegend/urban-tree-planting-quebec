"""Build the training dataset: aerial images and land cover labels on the same grid.

Usage: python src/dataset/prepare_dataset.py [flight ...]   (default: all of FLIGHTS)

Writes, for every 1 km tile of every flight of FLIGHTS (common.py), to data/dataset/:
    images/<flight>_<x>-<y>.tif  RGB image resampled to RESOLUTION (average)
    labels/<flight>_<x>-<y>.tif  land cover grouped into CLASSES, on the exact same grid

The 2021 CMQ flight has 1 km tiles, which define the grid. Other flights (3 km
tiles) are cut on that same grid, so a location has the same name, and thus
the same train/val/test split, in every flight; tiles they cover by less than
MIN_COVER are left out. Each flight is labelled with the land cover of its
year (FLIGHTS). Mineral surfaces are not plantable, except inside the
OpenStreetMap soil areas (MINERAL in common.py). Flights outside the land
cover (with a 'canopy_rmr') are cut into the 1 km squares of their own tiles
and labelled with the INSPQ canopy: tree, or NOT_TREE.

The labels are reprojected onto each tile's own grid, so the images keep
their CRS and no huge merged raster is needed. Pixels without imagery or
without land cover are labelled IGNORE. Tiles already on disk are skipped, so
the script can be re-run at any time and picks up where it left off.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_geom
from rasterio.windows import from_bounds

from common import (CANOPY_DIR, CLASS_NAMES, CLASSES, DATA_DIR, DATASET_DIR, FLIGHTS, IGNORE,
                    MINERAL, NOT_TREE, RESOLUTION, land_cover_path)

OSM_DIR = DATA_DIR / "osm"
GRID_FLIGHT = "2021_CMQ"  # flight whose tiles define the 1 km grid
MIN_COVER = 0.5           # smallest share of a tile a flight must cover to be kept

# Land cover code -> training class (CLASSES, in common.py). Mineral surfaces
# get their own value until the OpenStreetMap areas decide their class.
MINERAL_CLASS = len(CLASSES)
LOOKUP = np.full(256, IGNORE, dtype=np.uint8)
for cls, codes in CLASSES.items():
    LOOKUP[codes] = cls
LOOKUP[MINERAL] = MINERAL_CLASS
PLANTABLE, NOT_PLANTABLE = 1, 2


def tile_grid(src):
    """Return the transform and shape of `src` resampled to RESOLUTION."""
    shape = (round((src.bounds.top - src.bounds.bottom) / RESOLUTION),
             round((src.bounds.right - src.bounds.left) / RESOLUTION))
    return from_origin(src.bounds.left, src.bounds.top, RESOLUTION, RESOLUTION), shape


def labels_on_grid(land_cover, crs, transform, shape, lookup=LOOKUP,
                   resampling=Resampling.mode):
    """Land cover grouped with `lookup` (LOOKUP by default) and resampled onto a grid in `crs`.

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


def osm_areas():
    """OpenStreetMap soil and gravel areas (WGS 84 geometries), from data/osm/."""
    return {name: json.loads((OSM_DIR / f"{name}.geojson").read_text(encoding="utf-8"))["geometry"]
            for name in ("soil", "gravel")}


def split_minerals(labels, osm, crs, transform):
    """Turn the MINERAL_CLASS pixels of `labels` into plantable (bare soil) or not plantable.

    Bare soil is mineral surface inside an OpenStreetMap soil area (farmland,
    grass, park, vacant lot...) and not inside a gravel area (parking, pitch,
    railway, quarry...): gravel wins where they overlap, e.g. an infield in a park.
    """
    mineral = labels == MINERAL_CLASS
    if not mineral.any():
        return labels
    inside = {name: rasterize([transform_geom("EPSG:4326", crs, geometry)],
                              out_shape=labels.shape, transform=transform).astype(bool)
              for name, geometry in osm.items()}
    soil = inside["soil"] & ~inside["gravel"]
    labels[mineral] = np.where(soil[mineral], PLANTABLE, NOT_PLANTABLE)
    return labels


class CanopyLabels:
    """Tree / NOT_TREE labels from the INSPQ canopy sheets in data/canopy_cover/.

    The sheets hold the canopy height in metres at 1 m, 0 where there is no
    tree (also their NoData value). A pixel is a tree if the sheet has a
    height there, otherwise NOT_TREE.
    """

    def __init__(self):
        self.sheets = {}
        for path in sorted(CANOPY_DIR.glob("*.tif")):
            with rasterio.open(path) as src:
                self.sheets[path] = (src.crs, src.bounds)

    def __call__(self, crs, transform, shape):
        left, top = transform.c, transform.f
        right, bottom = left + shape[1] * transform.a, top + shape[0] * transform.e
        height = np.zeros(shape, dtype=np.uint8)
        for path, (sheet_crs, b) in self.sheets.items():
            footprint = transform_geom(crs, sheet_crs, mapping_box(left, bottom, right, top))
            xs, ys = zip(*footprint["coordinates"][0])
            if min(xs) > b.right or max(xs) < b.left or min(ys) > b.top or max(ys) < b.bottom:
                continue
            with rasterio.open(path) as src:
                reproject(rasterio.band(src, 1), height, dst_transform=transform, dst_crs=crs,
                          src_nodata=0, dst_nodata=0, init_dest_nodata=False,
                          resampling=Resampling.nearest)
        return np.where(height > 0, 0, NOT_TREE).astype(np.uint8)


def mapping_box(left, bottom, right, top):
    return {"type": "Polygon", "coordinates": [[(left, bottom), (right, bottom), (right, top),
                                                 (left, top), (left, bottom)]]}


def write(path, data, profile):
    """Write `data` (bands, rows, cols) to `path`, renaming it only once complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with rasterio.open(tmp, "w", driver="GTiff", **profile) as dst:
        dst.write(data)
    tmp.replace(path)


def read_flight(sources, bounds, shape, offset=None):
    """RGB image of the flight tiles `sources` ({path: bounds}) on a RESOLUTION grid over `bounds`.

    `offset` (east, north) in metres is where the imagery shows a point that
    the land cover has at (0, 0): the image is read that much away, so that
    it lines up with the labels. Black (0) is NoData; where tiles overlap, the
    first one with data is kept.
    """
    dx, dy = offset or (0, 0)
    left, bottom, right, top = bounds
    left, bottom, right, top = left + dx, bottom + dy, right + dx, top + dy
    image = np.zeros((3, *shape), dtype=np.uint8)
    for path, b in sources.items():
        x0, x1 = max(left, b.left), min(right, b.right)
        y0, y1 = max(bottom, b.bottom), min(top, b.top)
        if x0 >= x1 or y0 >= y1:
            continue
        rows = slice(round((top - y1) / RESOLUTION), round((top - y0) / RESOLUTION))
        cols = slice(round((x0 - left) / RESOLUTION), round((x1 - left) / RESOLUTION))
        with rasterio.open(path) as src:
            # Bands 1-3 are red, green, blue (the 2025 flight has infrared as band 4).
            part = src.read([1, 2, 3], window=from_bounds(x0, y0, x1, y1, src.transform),
                            out_shape=(3, rows.stop - rows.start, cols.stop - cols.start),
                            resampling=Resampling.average)
        region = image[:, rows, cols]
        empty = ~region.any(0)
        region[:, empty] = part[:, empty]
    return image


def prepare_tile(name, grid, read_image, make_labels, dest=DATASET_DIR):
    """Write the image and labels of tile `name` on `grid` (crs, transform, shape).

    `read_image()` returns the RGB image on the grid, or None if the flight
    covers too little of it; `make_labels(crs, transform, shape)` the labels.
    Returns 'done', 'already done' or 'not covered'.
    """
    image_path = dest / "images" / name
    label_path = dest / "labels" / name
    if image_path.exists() and label_path.exists():
        return "already done"
    crs, transform, shape = grid
    # Each file is only (re)built if missing, e.g. delete labels/ to rebuild only the labels.
    if image_path.exists():
        with rasterio.open(image_path) as src:
            image = src.read()
    else:
        image = read_image()
        if image is None:
            return "not covered"
    profile = dict(crs=crs, transform=transform, width=shape[1], height=shape[0],
                   dtype="uint8", compress="deflate", tiled=True)
    if not image_path.exists():
        write(image_path, image, dict(profile, count=3, nodata=0, photometric="RGB"))

    labels = make_labels(crs, transform, shape)
    labels[(image == 0).all(axis=0)] = IGNORE  # aerial NoData is black
    write(label_path, labels[np.newaxis], dict(profile, count=1, nodata=IGNORE))
    return "done"


def grid_tiles():
    """{location ('x-y'): (crs, transform, shape)} of the 1 km grid, from the GRID_FLIGHT tiles."""
    grid = {}
    for path in sorted(FLIGHTS[GRID_FLIGHT]["dir"].glob("*.tif")):
        with rasterio.open(path) as src:
            grid[path.stem.split("_")[-1]] = (src.crs, *tile_grid(src))
    return grid


def own_grid(sources, crs):
    """{location: (crs, transform, shape)} of the 1 km squares inside the tiles `sources`."""
    grid = {}
    for b in sources.values():
        # Bounds can be off by a few nanometres (e.g. 5360000.000000002).
        left, bottom, right, top = (round(v / 1000, 3) for v in (b.left, b.bottom, b.right, b.top))
        for x in range(int(np.ceil(left)), int(right // 1)):
            for y in range(int(np.ceil(bottom)), int(top // 1)):
                transform = from_origin(x * 1000, (y + 1) * 1000, RESOLUTION, RESOLUTION)
                size = round(1000 / RESOLUTION)
                grid[f"{x}-{y}"] = (crs, transform, (size, size))
    return grid


def flight_sources(flight):
    """({path: bounds}, crs) of the image files (GeoTIFF or JPEG2000) of `flight`."""
    sources, crs = {}, None
    for path in sorted(p for p in FLIGHTS[flight]["dir"].glob("*") if p.suffix in (".tif", ".jp2")):
        with rasterio.open(path) as src:
            sources[path], crs = src.bounds, src.crs
    return sources, crs


def flight_tiles(flight, grid):
    """Yield (name, grid, read_image) for every tile of `flight`."""
    if flight == GRID_FLIGHT:
        for path in sorted(FLIGHTS[flight]["dir"].glob("*.tif")):
            def read_image(path=path):
                with rasterio.open(path) as src:
                    _, shape = tile_grid(src)
                    return src.read([1, 2, 3], out_shape=(3, *shape), resampling=Resampling.average)
            yield path.name, grid[path.stem.split("_")[-1]], read_image
        return
    sources, crs = flight_sources(flight)
    if "canopy_rmr" in FLIGHTS[flight]:
        # A flight can be cut on the squares of another one, to compare them.
        grid = own_grid(*flight_sources(FLIGHTS[flight].get("grid_of", flight)))
    for location, (crs, transform, shape) in grid.items():
        left, top = transform.c, transform.f
        bounds = (left, top - shape[0] * RESOLUTION, left + shape[1] * RESOLUTION, top)
        inside = {p: b for p, b in sources.items()
                  if b.left < bounds[2] and b.right > bounds[0]
                  and b.bottom < bounds[3] and b.top > bounds[1]}
        if not inside:
            continue

        def read_image(inside=inside, bounds=bounds, shape=shape):
            image = read_flight(inside, bounds, shape, FLIGHTS[flight].get("offset"))
            return image if image.any(0).mean() >= MIN_COVER else None
        yield f"{flight}_{location}.tif", (crs, transform, shape), read_image


def prepare_dataset(flights=tuple(FLIGHTS), dest=DATASET_DIR):
    grid = grid_tiles()
    osm = osm_areas()
    for flight in flights:
        counts = np.zeros(256, dtype=np.int64)
        tiles = list(flight_tiles(flight, grid))
        if "canopy_rmr" in FLIGHTS[flight]:
            land_cover, make_labels = None, CanopyLabels()
        else:
            land_cover = rasterio.open(land_cover_path(FLIGHTS[flight]["land_cover"]))

            def make_labels(crs, transform, shape):
                labels = labels_on_grid(land_cover, crs, transform, shape)
                return split_minerals(labels, osm, crs, transform)
        for i, (name, tile, read_image) in enumerate(tiles, 1):
            status = prepare_tile(name, tile, read_image, make_labels, dest)
            print(f"[{flight} {i}/{len(tiles)}] {name}: {status}")
            if status != "not covered":
                with rasterio.open(dest / "labels" / name) as labels:
                    counts += np.bincount(labels.read(1).ravel(), minlength=256)
        if land_cover is not None:
            land_cover.close()
        total = max(counts.sum(), 1)
        print(f"{flight}: label share")
        for cls, name in zip(CLASSES, CLASS_NAMES):
            print(f"  {name:14} {counts[cls] / total:6.1%}")
        print(f"  {'not tree':14} {counts[NOT_TREE] / total:6.1%}")
        print(f"  {'ignored':14} {counts[IGNORE] / total:6.1%}")


if __name__ == "__main__":
    prepare_dataset(sys.argv[1:] or tuple(FLIGHTS))
