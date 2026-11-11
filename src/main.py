from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.widgets import Slider
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import array_bounds, from_origin
from rasterio.warp import reproject, transform_bounds

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AERIAL_DIR = DATA_DIR / "aerial_imagery"
CANOPY_DIR = DATA_DIR / "canopy_cover"
# Small downsampled copies of the aerial tiles, so the whole mosaic can be
# shown without decoding every full-resolution file each time.
PREVIEW_DIR = DATA_DIR / "preview"
PREVIEW_RES = 2.5  # preview pixel size in metres (1 km tile -> 400 x 400 px)


def tile_preview(path, bounds):
    """Return a small RGB copy (PREVIEW_RES pixels) of an aerial tile, cached on disk."""
    cache = PREVIEW_DIR / f"{path.stem}.png"
    if cache.exists():
        return np.round(plt.imread(cache)[..., :3] * 255).astype(np.uint8)
    shape = (round((bounds.top - bounds.bottom) / PREVIEW_RES),
             round((bounds.right - bounds.left) / PREVIEW_RES))
    with rasterio.open(path) as src:
        rgb = np.moveaxis(src.read([1, 2, 3], out_shape=(3, *shape)), 0, -1)
    PREVIEW_DIR.mkdir(exist_ok=True)
    plt.imsave(cache, rgb)
    return rgb


def preview_mosaic(bounds):
    """Assemble the previews of all tiles into one RGB array.

    `bounds` maps each tile path to its rasterio bounds. Returns the array and
    the (left, top) coordinates of its upper-left corner.
    """
    left = min(b.left for b in bounds.values())
    top = max(b.top for b in bounds.values())
    width = int(np.ceil((max(b.right for b in bounds.values()) - left) / PREVIEW_RES))
    height = int(np.ceil((top - min(b.bottom for b in bounds.values())) / PREVIEW_RES))
    mosaic = np.zeros((height, width, 3), dtype=np.uint8)

    to_build = sum(not (PREVIEW_DIR / f"{p.stem}.png").exists() for p in bounds)
    if to_build:
        print(f"Building previews for {to_build} new tiles (cached for next time)...")
    for path, b in bounds.items():
        rgb = tile_preview(path, b)
        row, col = round((top - b.top) / PREVIEW_RES), round((b.left - left) / PREVIEW_RES)
        region = mosaic[row:row + rgb.shape[0], col:col + rgb.shape[1]]
        rgb = rgb[:region.shape[0], :region.shape[1]]
        has_data = rgb.any(axis=-1)  # NoData is black; don't let it cover neighbours
        region[has_data] = rgb[has_data]
    return mosaic, (left, top)


def canopy_on_grid(crs, transform, shape):
    """Reproject the canopy tiles onto a grid; returns heights in m, 0 = no canopy."""
    out = np.zeros(shape, dtype=np.uint8)
    left, bottom, right, top = array_bounds(*shape, transform)
    for path in sorted(CANOPY_DIR.glob("*.tif")):
        with rasterio.open(path) as src:
            l, b, r, t = transform_bounds(src.crs, crs, *src.bounds)
            if l >= right or r <= left or b >= top or t <= bottom:
                continue
            tile = np.zeros(shape, dtype=np.uint8)
            reproject(rasterio.band(src, 1), tile, dst_transform=transform, dst_crs=crs,
                      src_nodata=0, dst_nodata=0, resampling=Resampling.nearest)
        np.maximum(out, tile, out=out)  # neighbouring canopy tiles overlap a little
    return out


def canopy_preview(crs, transform, shape):
    """Canopy reprojected onto the aerial preview grid, cached on disk."""
    cache = PREVIEW_DIR / f"canopy_{transform.c:.0f}_{transform.f:.0f}_{shape[0]}x{shape[1]}.npy"
    if cache.exists():
        return np.load(cache)
    print("Reprojecting the canopy onto the aerial grid (cached for next time)...")
    canopy = canopy_on_grid(crs, transform, shape)
    for old in PREVIEW_DIR.glob("canopy_*.npy"):  # grid changed: drop stale caches
        old.unlink()
    np.save(cache, canopy)
    return canopy


class AerialViewer:
    """Pan/zoom window over all downloaded aerial tiles with the canopy on top.

    Opens on the whole area covered by the aerial tiles. Zoomed out, the view
    is drawn from cached previews; zoomed in past the preview resolution, the
    visible area is re-read from the original files (down to 12 cm). The view
    is redrawn as soon as panning or zooming pauses. The slider sets the
    canopy opacity (0 hides it).
    """

    def __init__(self, paths, canopy_opacity=0.5):
        self.bounds = {}
        crs = set()
        for path in paths:
            with rasterio.open(path) as src:
                self.bounds[path] = src.bounds
                crs.add(src.crs)
                self.native_res = src.res[0]
        if len(crs) > 1:
            raise ValueError(f"Aerial tiles use several CRS ({crs}); keep a single project.")
        self.crs = crs.pop()

        self.mosaic, (self.left, self.top) = preview_mosaic(self.bounds)
        height, width = self.mosaic.shape[:2]
        self.canopy = canopy_preview(self.crs, from_origin(self.left, self.top, PREVIEW_RES,
                                                           PREVIEW_RES), (height, width))
        extent = (self.left, self.left + width * PREVIEW_RES,
                  self.top - height * PREVIEW_RES, self.top)

        self.fig, (self.ax, slider_ax) = plt.subplots(
            2, 1, figsize=(11, 10), height_ratios=[40, 1], layout="constrained")
        self.ax.set_facecolor("black")
        # Coarse copy of the whole mosaic, shown while a detailed view is computed.
        step = max(1, max(height, width) // 2000)
        self.ax.imshow(self.mosaic[::step, ::step], extent=extent)
        self.ax.autoscale(False)  # stop set_extent below from moving the view
        blank = np.zeros((1, 1), dtype=np.uint8)
        self.view = self.ax.imshow(np.dstack([blank] * 3), extent=extent, zorder=2,
                                   visible=False)
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(alpha=0)  # no canopy: fully transparent
        self.canopy_view = self.ax.imshow(np.ma.masked_equal(blank, 0), extent=extent,
                                          zorder=3, cmap=cmap, vmin=2, vmax=30,
                                          alpha=canopy_opacity, interpolation="nearest")
        self.fig.colorbar(self.canopy_view, ax=self.ax, shrink=0.6, extend="max",
                          label="Canopy height (m)")
        self.ax.set_xlabel(f"x (m, {self.crs})")

        self.slider = Slider(slider_ax, "Canopy opacity", 0, 1, valinit=canopy_opacity)
        self.slider.on_changed(self.set_opacity)

        self.timer = self.fig.canvas.new_timer(interval=250)
        self.timer.single_shot = True
        self.timer.add_callback(self.render)
        self.ax.callbacks.connect("xlim_changed", lambda _: self.timer.start())
        self.ax.callbacks.connect("ylim_changed", lambda _: self.timer.start())
        self.fig.canvas.mpl_connect("resize_event", lambda _: self.timer.start())
        self.timer.start()

    def set_opacity(self, value):
        self.canopy_view.set_alpha(value)
        self.fig.canvas.draw_idle()

    def from_previews(self, x0, y0, x1, y1, res):
        """Slice the preview mosaics to the view, skipping pixels to match `res`."""
        height, width = self.mosaic.shape[:2]
        step = max(1, int(res / PREVIEW_RES))
        c0 = int(np.clip((x0 - self.left) // PREVIEW_RES, 0, width))
        c1 = int(np.clip(np.ceil((x1 - self.left) / PREVIEW_RES), 0, width))
        r0 = int(np.clip((self.top - y1) // PREVIEW_RES, 0, height))
        r1 = int(np.clip(np.ceil((self.top - y0) / PREVIEW_RES), 0, height))
        window = (slice(r0, r1, step), slice(c0, c1, step))
        image, canopy = self.mosaic[window], self.canopy[window]
        if image.size == 0:
            return None, None, None
        rows, cols = image.shape[:2]
        return image, canopy, (self.left + c0 * PREVIEW_RES,
                               self.left + (c0 + cols * step) * PREVIEW_RES,
                               self.top - (r0 + rows * step) * PREVIEW_RES,
                               self.top - r0 * PREVIEW_RES)

    def from_tiles(self, x0, y0, x1, y1, res):
        """Read the view from the full-resolution files at `res` metres per pixel."""
        paths = [p for p, b in self.bounds.items()
                 if b.left < x1 and b.right > x0 and b.bottom < y1 and b.top > y0]
        if not paths:
            return None, None, None
        data, transform = merge(paths, bounds=(x0, y0, x1, y1), res=res, indexes=[1, 2, 3])
        image = np.moveaxis(data, 0, -1)
        canopy = canopy_on_grid(self.crs, transform, image.shape[:2])
        rows, cols = image.shape[:2]
        return image, canopy, (transform.c, transform.c + transform.a * cols,
                               transform.f + transform.e * rows, transform.f)

    def render(self):
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        res = (x1 - x0) / max(self.ax.bbox.width, 1)  # metres per screen pixel
        # Previews are still sharp enough up to 2x enlargement.
        if res >= PREVIEW_RES / 2:
            image, canopy, extent = self.from_previews(x0, y0, x1, y1, res)
            source = "previews"
        else:
            image, canopy, extent = self.from_tiles(x0, y0, x1, y1, max(res, self.native_res))
            source = "full-resolution files"
        if image is not None:
            # Only show the canopy where there is aerial imagery (NoData is black).
            canopy = np.where(image.any(axis=-1), canopy, 0)
        for artist, data in ((self.view, image), (self.canopy_view, canopy)):
            if data is None:
                artist.set_visible(False)
                continue
            artist.set_data(np.ma.masked_equal(data, 0) if artist is self.canopy_view else data)
            artist.set_extent(extent)
            artist.set_visible(True)
        self.ax.set_title(f"{len(self.bounds)} aerial tiles + canopy — "
                          f"{res:.2f} m/screen pixel, from {source}")
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


def main():
    AerialViewer(sorted(AERIAL_DIR.glob("*.tif"))).show()


if __name__ == "__main__":
    main()
