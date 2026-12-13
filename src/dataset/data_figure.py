"""Figure of the data on a Quebec City example, in French, for the poster.

Usage: python src/dataset/data_figure.py

Shows the same square of a dense neighbourhood in each source, at its source
resolution: the 2021 and 2025 aerial images, the CMQuébec 2021 land cover with
its original classes, and the INSPQ canopy height (black: no tree, white:
MAX_HEIGHT and up), side by side. Saved to data/figures/data_examples.png
(300 dpi) and .pdf, with a transparent background and the same text size as
model/architecture_figure.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from rasterio.windows import Window

from common import AERIAL_DIR, CANOPY_DIR, DATA_DIR, DATASET_DIR, FLIGHTS, LAND_COVER_PATH

FIGURE_PATH = DATA_DIR / "figures" / "data_examples"
# Dense neighbourhood with street trees and small yards: dataset tile, row and
# column of the square, and its side in pixels of 0.5 m (120 m).
TILE, ROW, COL, SIZE = "2021_CMQ_249-5188.tif", 480, 1440, 240
METRES = round(SIZE * 0.5)
MAX_HEIGHT = 20  # m: canopy height shown in white
TEXT = "#222222"
FONT, SMALL = 15, 14  # font sizes, in points, as in model/architecture_figure.py

# Land cover classes: code, French name and colour.
LAND_COVER = {3: ("arbre", "#1a9641"), 15: ("haie", "#006837"),
              12: ("végétation basse", "#a6d96a"), 8: ("surface minérale", "#c9a26b"),
              6: ("eau", "#2b83ba"), 1: ("bâtiment", "#4d4d4d"),
              11: ("surface imperméable", "#a6a6a6"), 4: ("véhicule", "#d95f02"),
              7: ("piscine", "#67d5f0"), 5: ("objets divers", "#7570b3")}


def read_2025(bounds, crs):
    """RGB image (rows, cols, 3) of the 2025 flight over `bounds`, at its 20 cm.

    Read where the 2025 imagery shows the square, by the flight's offset from
    the land cover (see read_flight in prepare_dataset.py).
    """
    dx, dy = FLIGHTS["2025_IEQM"]["offset"]
    left, bottom, right, top = bounds
    shifted = (left + dx, bottom + dy, right + dx, top + dy)
    for path in sorted(FLIGHTS["2025_IEQM"]["dir"].glob("*.tif")):
        with rasterio.open(path) as src:
            b = src.bounds
            if src.crs != crs or not (b.left <= shifted[0] and b.right >= shifted[2]
                                      and b.bottom <= shifted[1] and b.top >= shifted[3]):
                continue
            image = src.read((1, 2, 3), window=src.window(*shifted)).transpose(1, 2, 0)
            if image.any(-1).all():  # tiles overlap: take one with data everywhere
                return image
    raise SystemExit("No 2025 tile covers the example square")


def on_square(paths, bounds, crs, side, nodata=None):
    """First band of the rasters `paths` (in any CRS) on the square, `side` pixels wide."""
    out = np.zeros((side, side), dtype=np.uint8)
    for path in paths:
        with rasterio.open(path) as src:
            reproject(rasterio.band(src, 1), out, dst_crs=crs,
                      dst_transform=from_bounds(*bounds, side, side), src_nodata=nodata,
                      dst_nodata=nodata, init_dest_nodata=False, resampling=Resampling.nearest)
    return out


def read():
    """Images, land cover and canopy height of the example square, at their source resolution."""
    with rasterio.open(DATASET_DIR / "images" / TILE) as src:
        bounds, crs = src.window_bounds(Window(COL, ROW, SIZE, SIZE)), src.crs
    # The 2021 source tiles have the names and extents of the dataset tiles.
    with rasterio.open(AERIAL_DIR / TILE) as src:
        image_2021 = src.read((1, 2, 3), window=src.window(*bounds)).transpose(1, 2, 0)
    land_cover = on_square([LAND_COVER_PATH], bounds, crs, image_2021.shape[0])
    # Canopy sheets: height in metres at 1 m, 0 (also NoData) where there is no tree.
    canopy = on_square(sorted(CANOPY_DIR.glob("*.tif")), bounds, crs, METRES, nodata=0)
    return image_2021, read_2025(bounds, crs), land_cover, canopy


def main():
    image_2021, image_2025, land_cover, canopy = read()
    codes = list(LAND_COVER)
    lookup = np.zeros(256, dtype=np.uint8)
    lookup[codes] = np.arange(len(codes))  # land cover codes as indices into their colours

    # 14.4 in wide like the architecture figure, so both have the same text size
    # on the poster at the same width.
    fig = plt.figure(figsize=(14.4, 4.3))
    grid = fig.add_gridspec(1, 4, wspace=0.06, left=0, right=1, bottom=0, top=0.8)
    panels = [
        (image_2021, {}, "Orthophoto 2021", "CMQuébec, 12 cm"),
        (image_2025, {}, "Orthophoto 2025", "Gouv. du Québec, 20 cm"),
        (lookup[land_cover], {"cmap": ListedColormap([c for _, c in LAND_COVER.values()]),
                              "vmin": -0.5, "vmax": len(codes) - 0.5},
         "Couverture du sol 2021", "CMQuébec, 12 cm"),
        (canopy, {"cmap": "gray", "vmin": 0, "vmax": MAX_HEIGHT}, "Canopée 2022", "INSPQ, 1 m"),
    ]
    for cell, (data, style, title, source) in zip(grid, panels):
        ax = fig.add_subplot(cell)
        ax.imshow(data, interpolation="nearest", **style)
        ax.set_axis_off()
        ax.set_title(source, fontsize=SMALL, color=TEXT, pad=6)
        ax.text(0.5, 1.12, title, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=FONT, fontweight="bold", color=TEXT)

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(f"{FIGURE_PATH}{suffix}", dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved {FIGURE_PATH}.png and .pdf")


if __name__ == "__main__":
    main()
