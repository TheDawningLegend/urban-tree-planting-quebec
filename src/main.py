from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib import patheffects
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.widgets import Button, Slider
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
# Largest area the model is run on at once (16 km² is 64 million pixels at 0.5 m).
MAX_DETECT_AREA = 16e6
ZOOM_STEP = 1.25  # zoom factor for one scroll wheel notch
# Exported figures (for the poster): image width in pixels and print resolution.
FIGURES_DIR = DATA_DIR / "figures"
EXPORT_PIXELS = 3000
EXPORT_DPI = 300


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


def grid_extent(transform, shape):
    """imshow extent (left, right, bottom, top) of a north-up grid."""
    rows, cols = shape
    return (transform.c, transform.c + transform.a * cols,
            transform.f + transform.e * rows, transform.f)


def class_shares(classes, n):
    """Fraction of the (unmasked) pixels of a masked class array in each of `n` classes."""
    counts = np.bincount(classes.compressed(), minlength=n)
    return counts / max(counts.sum(), 1)


def view_window(array, extent, x0, y0, x1, y1):
    """Part of a north-up `array` with imshow `extent` that lies inside (x0, y0, x1, y1)."""
    left, right, bottom, top = extent
    rows, cols = array.shape
    xres, yres = (right - left) / cols, (top - bottom) / rows
    r0, r1 = int((top - y1) // yres), int(np.ceil((top - y0) / yres))
    c0, c1 = int((x0 - left) // xres), int(np.ceil((x1 - left) / xres))
    return array[max(r0, 0):r1, max(c0, 0):c1]


def add_scale_bar(ax):
    """Draw a white scale bar in the lower left corner of a map in metres."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    width, height = x1 - x0, y1 - y0
    # Longest "nice" length (1, 2 or 5 x 10^n m) up to a quarter of the width.
    magnitude = 10 ** np.floor(np.log10(width / 4))
    length = max(m * magnitude for m in (1, 2, 5) if m * magnitude <= width / 4)
    label = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
    x, y = x0 + 0.04 * width, y0 + 0.04 * height
    outline = [patheffects.withStroke(linewidth=6, foreground="black")]
    ax.plot([x, x + length], [y, y], color="white", linewidth=3, solid_capstyle="butt",
            path_effects=outline)
    ax.text(x + length / 2, y + 0.015 * height, label, color="white", ha="center",
            va="bottom", path_effects=[patheffects.withStroke(linewidth=3, foreground="black")])


class AerialViewer:
    """Pan/zoom window over all downloaded aerial tiles with the canopy on top.

    Opens on the whole area covered by the aerial tiles. Zoomed out, the view
    is drawn from cached previews; zoomed in past the preview resolution, the
    visible area is re-read from the original files (down to 12 cm). The view
    is redrawn as soon as panning or zooming pauses. Drag with the left mouse
    button to pan and use the scroll wheel to zoom around the cursor (the
    toolbar's home button goes back to the whole area). The "Detect" button
    runs the model on the visible area and shows the predicted classes on top;
    they stay in place while panning, until the next detection, and the
    "Hide detection" button hides or shows them. The sliders set the canopy
    and prediction opacities (0 hides them). The "Export figure" button saves
    the visible area as a figure for the poster (see export).
    """

    def __init__(self, paths, canopy_opacity=0.5, prediction_opacity=0.6):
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

        # Map and controls in separate subfigures, so that the canopy colorbar
        # next to the map doesn't squeeze the controls below it.
        self.fig = plt.figure(figsize=(11, 10), layout="constrained")
        map_fig, controls_fig = self.fig.subfigures(2, 1, height_ratios=[40, 3.5])
        self.ax = map_fig.subplots()
        axes = controls_fig.subplot_mosaic(
            [["canopy"] * 3 + ["prediction"] * 3,
             ["detect"] * 2 + ["toggle"] * 2 + ["export"] * 2], height_ratios=[1, 1.4])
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
        map_fig.colorbar(self.canopy_view, ax=self.ax, shrink=0.6, extend="max",
                         label="Canopy height (m)")
        self.ax.set_xlabel(f"x (m, {self.crs})")

        self.slider = Slider(axes["canopy"], "Canopy opacity", 0, 1, valinit=canopy_opacity)
        self.slider.on_changed(lambda value: self.set_opacity(self.canopy_view, value))

        # Model prediction, filled by detect().
        self.model = None
        self.prediction_view = self.ax.imshow(np.ma.masked_all((1, 1)), extent=extent, zorder=4,
                                              alpha=prediction_opacity, interpolation="nearest",
                                              visible=False)
        self.prediction_slider = Slider(axes["prediction"], "Prediction opacity", 0, 1,
                                        valinit=prediction_opacity)
        self.prediction_slider.on_changed(
            lambda value: self.set_opacity(self.prediction_view, value))
        self.detect_button = Button(axes["detect"], "Detect on visible area")
        self.detect_button.on_clicked(self.detect)
        self.legend = None
        self.toggle_button = Button(axes["toggle"], "Hide detection")
        self.toggle_button.on_clicked(self.toggle_detection)
        self.export_button = Button(axes["export"], "Export figure")
        self.export_button.on_clicked(self.export)
        self.status = self.source = ""

        self.timer = self.fig.canvas.new_timer(interval=250)
        self.timer.single_shot = True
        self.timer.add_callback(self.render)
        self.ax.callbacks.connect("xlim_changed", lambda _: self.timer.start())
        self.ax.callbacks.connect("ylim_changed", lambda _: self.timer.start())
        self.fig.canvas.mpl_connect("resize_event", lambda _: self.timer.start())
        self.timer.start()

        # Mouse navigation: drag to pan, scroll to zoom.
        self.drag = None
        self.fig.canvas.mpl_connect("button_press_event", self.start_drag)
        self.fig.canvas.mpl_connect("motion_notify_event", self.drag_to)
        self.fig.canvas.mpl_connect("button_release_event", self.end_drag)
        self.fig.canvas.mpl_connect("scroll_event", self.zoom)

    def set_opacity(self, artist, value):
        artist.set_alpha(value)
        self.fig.canvas.draw_idle()

    def start_drag(self, event):
        toolbar = self.fig.canvas.toolbar
        if (event.inaxes is not self.ax or event.button != 1
                or (toolbar is not None and toolbar.mode)):  # leave the toolbar modes alone
            return
        self.drag = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim())

    def drag_to(self, event):
        if self.drag is None:
            return
        x, y, (x0, x1), (y0, y1) = self.drag
        # Screen pixels to metres, from the limits at the start of the drag.
        dx = (event.x - x) * (x1 - x0) / self.ax.bbox.width
        dy = (event.y - y) * (y1 - y0) / self.ax.bbox.height
        self.ax.set_xlim(x0 - dx, x1 - dx)
        self.ax.set_ylim(y0 - dy, y1 - dy)
        self.fig.canvas.draw_idle()

    def end_drag(self, _event):
        self.drag = None

    def zoom(self, event):
        """Zoom in (scroll up) or out around the point under the cursor."""
        if event.inaxes is not self.ax:
            return
        factor = ZOOM_STEP ** -event.step
        x, y = event.xdata, event.ydata
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self.ax.set_xlim(x + (x0 - x) * factor, x + (x1 - x) * factor)
        self.ax.set_ylim(y + (y0 - y) * factor, y + (y1 - y) * factor)
        self.fig.canvas.draw_idle()

    def toggle_detection(self, _event=None):
        """Hide or show the last detection (and its legend)."""
        if self.legend is None:
            self.set_status("No detection yet: press \"Detect on visible area\"")
            return
        self.show_detection(not self.prediction_view.get_visible())

    def show_detection(self, visible):
        self.prediction_view.set_visible(visible)
        self.legend.set_visible(visible)
        self.toggle_button.label.set_text("Hide detection" if visible else "Show detection")
        self.fig.canvas.draw_idle()

    def view_bounds(self):
        """The visible area (x0, y0, x1, y1), cut to the area covered by the tiles."""
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        return (max(x0, min(b.left for b in self.bounds.values())),
                max(y0, min(b.bottom for b in self.bounds.values())),
                min(x1, max(b.right for b in self.bounds.values())),
                min(y1, max(b.top for b in self.bounds.values())))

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

    def read_tiles(self, x0, y0, x1, y1, res, resampling=Resampling.nearest):
        """Read an area of the full-resolution files at `res` metres per pixel.

        Returns the RGB image (bands first, black where there is no imagery)
        and its transform, or (None, None) if no tile covers the area.
        """
        paths = [p for p, b in self.bounds.items()
                 if b.left < x1 and b.right > x0 and b.bottom < y1 and b.top > y0]
        if not paths:
            return None, None
        return merge(paths, bounds=(x0, y0, x1, y1), res=res, indexes=[1, 2, 3],
                     resampling=resampling)

    def from_tiles(self, x0, y0, x1, y1, res):
        """Read the view from the full-resolution files at `res` metres per pixel."""
        data, transform = self.read_tiles(x0, y0, x1, y1, res)
        if data is None:
            return None, None, None
        image = np.moveaxis(data, 0, -1)
        canopy = canopy_on_grid(self.crs, transform, image.shape[:2])
        return image, canopy, grid_extent(transform, image.shape[:2])

    def detect(self, _event=None):
        """Run the model on the visible area and show the predicted classes."""
        # Imported here: torch is slow to load and not needed just to browse.
        from predict import load_model, predict_image
        from prepare_dataset import RESOLUTION
        from show_predictions import COLOURS
        from train import CLASS_NAMES

        x0, y0, x1, y1 = self.view_bounds()
        area = (x1 - x0) * (y1 - y0)
        if area <= 0:
            self.set_status("Detection: no imagery in view")
            return
        if area > MAX_DETECT_AREA:
            self.set_status(f"Detection: zoom in, the view is {area / 1e6:.0f} km² "
                            f"(at most {MAX_DETECT_AREA / 1e6:.0f} km²)")
            return
        self.set_status(f"Detecting on {area / 1e6:.2f} km²...")
        self.fig.canvas.draw()  # show the message before the long computation
        self.fig.canvas.flush_events()
        if self.model is None:
            self.model, self.device = load_model()
        # The model was trained on images averaged down to RESOLUTION.
        image, transform = self.read_tiles(x0, y0, x1, y1, RESOLUTION, Resampling.average)
        classes = predict_image(self.model, self.device, image)
        classes = np.ma.masked_where(~image.any(0), classes)  # no imagery: transparent

        self.prediction_view.set_data(classes)
        self.prediction_view.set_cmap(ListedColormap(COLOURS))
        self.prediction_view.set_clim(-0.5, len(COLOURS) - 0.5)
        self.prediction_view.set_extent(grid_extent(transform, classes.shape))
        shares = class_shares(classes, len(COLOURS))
        self.legend = self.ax.legend(handles=[Patch(color=c, label=f"{name} ({share:.0%})")
                                for c, name, share in zip(COLOURS, CLASS_NAMES, shares)],
                       loc="upper right", title="Prediction", framealpha=0.8)
        self.show_detection(True)
        self.set_status(f"Detected on {area / 1e6:.2f} km²: {shares[1]:.0%} plantable")
        print(self.status)

    def export(self, _event=None):
        """Save the visible area as a figure, in data/figures/ as PNG and PDF.

        The aerial image is re-read for the figure at about EXPORT_PIXELS
        pixels wide. When a detection covers the view, the figure has a second
        panel with the prediction on top of the image (at the opacity of the
        slider) and a legend with the share of each class in the view. Both
        panels have a scale bar; there is no title, the poster gives it.
        """
        from show_predictions import COLOURS
        from train import CLASS_NAMES

        x0, y0, x1, y1 = self.view_bounds()
        if x1 <= x0 or y1 <= y0:
            self.set_status("Export: no imagery in view")
            return
        res = max(self.native_res, (x1 - x0) / EXPORT_PIXELS)
        if res >= PREVIEW_RES:
            image, _, extent = self.from_previews(x0, y0, x1, y1, res)
        else:
            data, transform = self.read_tiles(x0, y0, x1, y1, res, Resampling.average)
            image, extent = np.moveaxis(data, 0, -1), grid_extent(transform, data.shape[1:])
        # No imagery (black) is transparent rather than black on the poster.
        image = np.dstack([image, np.where(image.any(-1), 255, 0).astype(np.uint8)])
        classes = None
        if self.prediction_view.get_visible():
            classes = self.prediction_view.get_array()
            left, right, bottom, top = self.prediction_view.get_extent()
            covers = left <= x0 and right >= x1 and bottom <= y0 and top >= y1
            classes = classes if covers else None

        panels = 1 if classes is None else 2
        with plt.rc_context({"font.size": 14}):
            fig, axes = plt.subplots(1, panels, squeeze=False, layout="constrained",
                                     figsize=(7 * panels, 7 * (y1 - y0) / (x1 - x0) + 0.8))
            for ax in axes[0]:
                ax.imshow(image, extent=extent, interpolation="antialiased")
                ax.set_xlim(x0, x1)
                ax.set_ylim(y0, y1)
                ax.set_axis_off()
                add_scale_bar(ax)
            if classes is not None:
                axes[0, 1].imshow(classes, extent=self.prediction_view.get_extent(),
                                  cmap=ListedColormap(COLOURS), vmin=-0.5,
                                  vmax=len(COLOURS) - 0.5, interpolation="nearest",
                                  alpha=self.prediction_slider.val)
                in_view = view_window(classes, self.prediction_view.get_extent(), x0, y0, x1, y1)
                shares = class_shares(in_view, len(COLOURS))
                fig.legend(handles=[Patch(color=c, label=f"{name} ({share:.0%})")
                                    for c, name, share in zip(COLOURS, CLASS_NAMES, shares)],
                           loc="outside lower center", ncol=len(COLOURS), frameon=False)
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            name = f"view_{x0:.0f}_{y0:.0f}_{(x1 - x0) / 1000:.1f}km"
            for suffix in (".png", ".pdf"):
                fig.savefig(FIGURES_DIR / f"{name}{suffix}", dpi=EXPORT_DPI,
                            bbox_inches="tight", pad_inches=0.05, transparent=True)
            plt.close(fig)
        self.set_status(f"Exported {FIGURES_DIR / name}.png and .pdf")
        print(self.status)

    def set_status(self, text):
        self.status = text
        self.update_title()
        self.fig.canvas.draw_idle()

    def update_title(self, source=None):
        if source is not None:
            self.source = source
        self.ax.set_title(f"{len(self.bounds)} aerial tiles + canopy — {self.source}"
                          + (f"\n{self.status}" if self.status else ""))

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
        self.update_title(f"{res:.2f} m/screen pixel, from {source}")
        self.fig.canvas.draw_idle()

    def show(self):
        plt.show()


def main():
    AerialViewer(sorted(AERIAL_DIR.glob("*.tif"))).show()


if __name__ == "__main__":
    main()
