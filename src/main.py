from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SATELLITE_DIR = DATA_DIR / "satellite_imagery"
CANOPY_DIR = DATA_DIR / "canopy_cover"


def describe_raster(path):
    """Print the main metadata of a raster file without loading its pixels."""
    with rasterio.open(path) as src:
        print(f"File:       {path.name}")
        print(f"Size:       {path.stat().st_size / 1e6:.1f} MB")
        print(f"Driver:     {src.driver}")
        print(f"Dimensions: {src.width} x {src.height} px, {src.count} band(s)")
        print(f"Data types: {', '.join(src.dtypes)}")
        print(f"CRS:        {src.crs}")
        print(f"Resolution: {src.res[0]} x {src.res[1]} (CRS units)")
        print(f"Bounds:     {src.bounds}")
        print(f"NoData:     {src.nodata}")
        print(f"Bands:      {src.descriptions}")
        print(f"Colour:     {[ci.name for ci in src.colorinterp]}")
        print(f"Overviews:  {src.overviews(1)}")
        print()


def show_rasters(satellite_path, canopy_path, max_pixels=1500):
    """Plot the satellite image, the canopy tile and the canopy under the image.

    Rasters are read downsampled to at most `max_pixels` per side so even the
    900 MB image displays quickly.
    """
    with rasterio.open(satellite_path) as sat, rasterio.open(canopy_path) as canopy:
        scale = max(sat.width, sat.height) / max_pixels
        shape = (3, int(sat.height / scale), int(sat.width / scale))
        rgb = np.moveaxis(sat.read([1, 2, 3], out_shape=shape), 0, -1)

        scale = max(canopy.width, canopy.height) / max_pixels
        shape = (int(canopy.height / scale), int(canopy.width / scale))
        canopy_full = canopy.read(1, out_shape=shape, masked=True)

        # Satellite footprint expressed in the canopy file's coordinate system
        footprint = transform_bounds(sat.crs, canopy.crs, *sat.bounds)
        window = from_bounds(*footprint, transform=canopy.transform)
        canopy_crop = canopy.read(1, window=window, masked=True)
        canopy_extent = (canopy.bounds.left, canopy.bounds.right,
                         canopy.bounds.bottom, canopy.bounds.top)

    cmap = plt.get_cmap("Greens").copy()
    cmap.set_bad("#eeeeee")  # NoData / no canopy
    height_range = {"vmin": 0, "vmax": 30, "cmap": cmap}

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), layout="constrained")

    axes[0].imshow(rgb)
    axes[0].set_title(f"Satellite image (RGB)\n{satellite_path.name}")

    axes[1].imshow(canopy_full, extent=canopy_extent, **height_range)
    left, bottom, right, top = footprint
    axes[1].plot([left, right, right, left, left], [bottom, bottom, top, top, bottom],
                 color="#d62728", linewidth=2, label="Satellite image area")
    axes[1].legend(loc="upper right")
    axes[1].set_title(f"Canopy tile\n{canopy_path.name}")

    image = axes[2].imshow(canopy_crop, **height_range)
    axes[2].set_title("Canopy under the satellite image")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes[1:], shrink=0.8, extend="max",
                 label="Canopy value (likely height in m)")
    plt.show()


def main():
    for folder in (SATELLITE_DIR, CANOPY_DIR):
        print(f"=== {folder.name} ===")
        for path in sorted(folder.glob("*.tif")):
            describe_raster(path)

    satellite_path = next(SATELLITE_DIR.glob("*.tif"))
    canopy_path = next(CANOPY_DIR.glob("*.tif"))
    show_rasters(satellite_path, canopy_path)


if __name__ == "__main__":
    main()
