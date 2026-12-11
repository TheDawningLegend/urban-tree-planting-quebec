"""Interactive map of the aerial imagery, to run the model on any area and export figures.

Usage: python src/main.py

Opens a window with the map of the aerial tiles of a flight on the left and a
sidebar on the right. Drag to pan and scroll to zoom. In the sidebar, choose
the imagery (any flight of FLIGHTS on disk) and the model (any file of
data/models/), then "Detect on visible area" runs the model on what is in
view and shows the predicted classes on top, as pixels or as plantable zones
(click a zone for its stats). "Export figure" saves the view to
data/figures/ for the poster.
"""
import sys
import traceback

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib import patheffects
from matplotlib.collections import PatchCollection
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFormLayout, QLabel, QMainWindow,
                             QPushButton, QSlider, QSplitter, QVBoxLayout, QWidget)
from rasterio.enums import Resampling
from rasterio.merge import merge
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from analysis.zones import PLANTABLE, TREE, plantable_zones
from common import CLASS_NAMES, COLOURS, DATA_DIR, FLIGHTS, MODELS_DIR, RESOLUTION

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


def preview_mosaic(bounds, progress=None):
    """Assemble the previews of all tiles into one RGB array.

    `bounds` maps each tile path to its rasterio bounds. Returns the array and
    the (left, top) coordinates of its upper-left corner. `progress(done,
    total)` is called after each preview built.
    """
    left = min(b.left for b in bounds.values())
    top = max(b.top for b in bounds.values())
    width = int(np.ceil((max(b.right for b in bounds.values()) - left) / PREVIEW_RES))
    height = int(np.ceil((top - min(b.bottom for b in bounds.values())) / PREVIEW_RES))
    mosaic = np.zeros((height, width, 3), dtype=np.uint8)

    to_build = sum(not (PREVIEW_DIR / f"{p.stem}.png").exists() for p in bounds)
    if to_build:
        print(f"Building previews for {to_build} new tiles (cached for next time)...")
    built = 0
    for path, b in bounds.items():
        if progress and not (PREVIEW_DIR / f"{path.stem}.png").exists():
            built += 1
            progress(built, to_build)
        rgb = tile_preview(path, b)
        row, col = round((top - b.top) / PREVIEW_RES), round((b.left - left) / PREVIEW_RES)
        region = mosaic[row:row + rgb.shape[0], col:col + rgb.shape[1]]
        rgb = rgb[:region.shape[0], :region.shape[1]]
        has_data = rgb.any(axis=-1)  # NoData is black; don't let it cover neighbours
        region[has_data] = rgb[has_data]
    return mosaic, (left, top)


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


def class_colours():
    """Colour map of the predicted classes, one colour per class value."""
    return ListedColormap(COLOURS)


def class_legend(shares):
    """Legend handles for the predicted classes, with the share of each in the label."""
    return [Patch(color=c, label=f"{name} ({share:.0%})")
            for c, name, share in zip(COLOURS, CLASS_NAMES, shares)]


def polygon_path(geometry):
    """matplotlib path of a shapely polygon or multipolygon, holes included."""
    # Exteriors counter-clockwise and holes clockwise, so the holes stay empty.
    polygons = [orient(p) for p in getattr(geometry, "geoms", [geometry])
                if isinstance(p, Polygon) and not p.is_empty]
    rings = [r for p in polygons for r in (p.exterior, *p.interiors)]
    if not rings:
        return MplPath(np.empty((0, 2)))
    vertices = np.concatenate([np.asarray(r.coords) for r in rings])
    codes = np.concatenate([[MplPath.MOVETO] + [MplPath.LINETO] * (len(r.coords) - 2)
                            + [MplPath.CLOSEPOLY] for r in rings])
    return MplPath(vertices, codes)


def zone_colours(zones, opacity):
    """Face colours of the patches of zone_patches: plantable, then trees, then outlines."""
    plantable = matplotlib.colors.to_rgba(COLOURS[PLANTABLE], opacity)
    tree = matplotlib.colors.to_rgba(COLOURS[TREE], opacity)
    return [plantable] * len(zones) + [tree] * len(zones) + [(0, 0, 0, 0)] * len(zones)


def zone_patches(zones, opacity, **kwargs):
    """Patches of the plantable `zones` (see analysis/zones.py): their plantable
    part in yellow, their trees in green, and their outlines."""
    paths = ([polygon_path(z["geometry"].difference(z["trees"])) for z in zones]
             + [polygon_path(z["trees"]) for z in zones]
             + [polygon_path(z["geometry"]) for z in zones])
    edges = ["none"] * (2 * len(zones)) + ["black"] * len(zones)
    return PatchCollection([PathPatch(p) for p in paths], facecolor=zone_colours(zones, opacity),
                           edgecolor=edges, linewidth=0.8, **kwargs)


def zone_legend(zones):
    """Legend handles of the plantable zones, with their number, total surface and trees."""
    area = sum(z["area"] for z in zones)
    trees = sum(z["area"] * z["shares"][TREE] for z in zones)
    return [Patch(facecolor=COLOURS[PLANTABLE], edgecolor="black",
                  label=f"{len(zones)} plantable zones ({area / 1e4:.2f} ha)"),
            Patch(facecolor=COLOURS[TREE], edgecolor="black",
                  label=f"trees in them ({trees / area if area else 0:.0%})")]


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


def save_figure(path, view, image, extent, classes=None, classes_extent=None, opacity=0.6,
                zones=None):
    """Save a figure of the area `view` (x0, y0, x1, y1) to `path` as PNG and PDF.

    One panel with the aerial `image` (RGBA, with its imshow `extent`), plus a
    second one with the predicted `classes` on top when given, and a legend
    with the share of each class in the view, or with the plantable `zones`
    instead when given. Both panels have a scale bar; there is no title, the
    poster gives it.
    """
    x0, y0, x1, y1 = view
    panels = 1 if classes is None and zones is None else 2
    with plt.rc_context({"font.size": 14}):
        fig, axes = plt.subplots(1, panels, squeeze=False, layout="constrained",
                                 figsize=(7 * panels, 7 * (y1 - y0) / (x1 - x0) + 0.8))
        for ax in axes[0]:
            ax.imshow(image, extent=extent, interpolation="antialiased")
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_axis_off()
            add_scale_bar(ax)
        if zones is not None:
            axes[0, 1].add_collection(zone_patches(zones, opacity))
            fig.legend(handles=zone_legend(zones), loc="outside lower center", ncol=2, frameon=False)
        elif classes is not None:
            cmap = class_colours()
            axes[0, 1].imshow(classes, extent=classes_extent, cmap=cmap, vmin=-0.5,
                              vmax=cmap.N - 0.5, interpolation="nearest", alpha=opacity)
            shares = class_shares(view_window(classes, classes_extent, *view), cmap.N)
            fig.legend(handles=class_legend(shares), loc="outside lower center",
                       ncol=cmap.N, frameon=False)
        for suffix in (".png", ".pdf"):
            # Not with_suffix: names like "..._1.5km" already contain a dot.
            fig.savefig(f"{path}{suffix}", dpi=EXPORT_DPI, bbox_inches="tight",
                        pad_inches=0.05, transparent=True)
        plt.close(fig)


class MapView:
    """Pan/zoom map over the aerial tiles of one flight, drawn with matplotlib.

    Opens on the whole area covered by the tiles. Zoomed out, the view is
    drawn from cached previews; zoomed in past the preview resolution, it is
    re-read from the original files. The view is redrawn as soon as panning or
    zooming pauses. `on_status` receives the messages for the user and
    `on_source` where the view is drawn from.
    """

    def __init__(self, on_status, on_source):
        self.on_status, self.on_source = on_status, on_source
        self.fig = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot()
        self.ax.set_facecolor("black")
        blank = np.zeros((1, 1, 3), dtype=np.uint8)
        # Coarse copy of the whole mosaic, shown while a detailed view is computed.
        self.overview = self.ax.imshow(blank)
        self.view = self.ax.imshow(blank, zorder=2, visible=False)
        self.prediction_view = self.ax.imshow(np.ma.masked_all((1, 1)), zorder=4,
                                              interpolation="nearest", visible=False)
        self.legend = None
        self.bounds = {}
        # Last detection: classes on their grid, the zones once grouped, and how
        # they are shown ('pixels' or 'zones').
        self.classes = self.transform = self.zones = None
        self.display, self.visible, self.opacity = "pixels", True, 0.6
        self.zone_artist = self.selected_artist = None
        self.on_click = None  # called with (x, y) on a click without dragging

        self.timer = self.canvas.new_timer(interval=250)
        self.timer.single_shot = True
        self.timer.add_callback(self.render)
        self.ax.callbacks.connect("xlim_changed", lambda _: self.timer.start())
        self.ax.callbacks.connect("ylim_changed", lambda _: self.timer.start())
        self.canvas.mpl_connect("resize_event", lambda _: self.timer.start())
        # Mouse navigation: drag to pan, scroll to zoom.
        self.drag = None
        self.canvas.mpl_connect("button_press_event", self.start_drag)
        self.canvas.mpl_connect("motion_notify_event", self.drag_to)
        self.canvas.mpl_connect("button_release_event", self.end_drag)
        self.canvas.mpl_connect("scroll_event", self.zoom)

    def load(self, paths, progress=None):
        """Show the tiles `paths` (all in one CRS), zoomed out on their whole area."""
        self.bounds = {}
        crs = set()
        for path in paths:
            with rasterio.open(path) as src:
                self.bounds[path] = src.bounds
                crs.add(src.crs)
                self.native_res = src.res[0]
        if len(crs) > 1:
            raise ValueError(f"Aerial tiles use several CRS ({crs}); keep a single project.")
        crs = crs.pop()
        self.mosaic, (self.left, self.top) = preview_mosaic(self.bounds, progress)
        height, width = self.mosaic.shape[:2]
        # Area covered by the tiles, as an imshow extent (left, right, bottom, top).
        self.extent = (self.left, self.left + width * PREVIEW_RES,
                       self.top - height * PREVIEW_RES, self.top)
        step = max(1, max(height, width) // 2000)
        self.overview.set_data(self.mosaic[::step, ::step])
        self.overview.set_extent(self.extent)
        self.view.set_visible(False)
        self.clear_detection()
        self.ax.set_xlabel(f"x (m, {crs})")
        self.ax.set_xlim(self.extent[:2])
        self.ax.set_ylim(self.extent[2:])
        self.ax.set_aspect("equal")
        self.canvas.draw_idle()

    def start_drag(self, event):
        """Start panning on a left click in the map, unless a toolbar mode is on."""
        toolbar = self.canvas.toolbar
        if (event.inaxes is not self.ax or event.button != 1
                or (toolbar is not None and toolbar.mode)):  # leave the toolbar modes alone
            return
        self.drag = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim())
        self.press = (event.x, event.y, event.xdata, event.ydata)

    def drag_to(self, event):
        if self.drag is None:
            return
        x, y, (x0, x1), (y0, y1) = self.drag
        # Screen pixels to metres, from the limits at the start of the drag.
        dx = (event.x - x) * (x1 - x0) / self.ax.bbox.width
        dy = (event.y - y) * (y1 - y0) / self.ax.bbox.height
        self.ax.set_xlim(x0 - dx, x1 - dx)
        self.ax.set_ylim(y0 - dy, y1 - dy)
        self.canvas.draw_idle()

    def end_drag(self, event):
        if self.drag is not None and self.on_click is not None:
            x, y, xdata, ydata = self.press
            if abs(event.x - x) < 4 and abs(event.y - y) < 4:  # a click, not a pan
                self.on_click(xdata, ydata)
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
        self.canvas.draw_idle()

    def view_bounds(self):
        """The visible area (x0, y0, x1, y1), cut to the area covered by the tiles."""
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        left, right, bottom, top = self.extent
        return max(x0, left), max(y0, bottom), min(x1, right), min(y1, top)

    def from_previews(self, x0, y0, x1, y1, res):
        """Slice the preview mosaic to the view, skipping pixels to match `res`."""
        height, width = self.mosaic.shape[:2]
        step = max(1, int(res / PREVIEW_RES))
        c0 = int(np.clip((x0 - self.left) // PREVIEW_RES, 0, width))
        c1 = int(np.clip(np.ceil((x1 - self.left) / PREVIEW_RES), 0, width))
        r0 = int(np.clip((self.top - y1) // PREVIEW_RES, 0, height))
        r1 = int(np.clip(np.ceil((self.top - y0) / PREVIEW_RES), 0, height))
        window = (slice(r0, r1, step), slice(c0, c1, step))
        image = self.mosaic[window]
        if image.size == 0:
            return None, None
        rows, cols = image.shape[:2]
        return image, (self.left + c0 * PREVIEW_RES,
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

    def from_tiles(self, x0, y0, x1, y1, res, resampling=Resampling.nearest):
        """read_tiles as an RGB image (bands last) and its imshow extent."""
        data, transform = self.read_tiles(x0, y0, x1, y1, res, resampling)
        if data is None:
            return None, None
        return np.moveaxis(data, 0, -1), grid_extent(transform, data.shape[1:])

    def show_classes(self, classes, transform):
        """Keep the predicted `classes` (masked array on `transform`) and draw them."""
        self.classes, self.transform, self.zones = classes, transform, None
        cmap = class_colours()
        self.prediction_view.set_data(classes)
        self.prediction_view.set_cmap(cmap)
        self.prediction_view.set_clim(-0.5, cmap.N - 0.5)
        self.prediction_view.set_extent(grid_extent(transform, classes.shape))
        self.set_zones(None)
        return class_shares(classes, cmap.N)

    def set_zones(self, zones):
        """Keep the plantable `zones` of the last detection and redraw it."""
        self.zones = zones
        if self.zone_artist is not None:
            self.zone_artist.remove()
            self.zone_artist = None
        if zones:
            self.zone_artist = self.ax.add_collection(zone_patches(zones, self.opacity, zorder=4))
        self.select_zone(None)
        self.redraw_detection()

    def select_zone(self, zone):
        """Outline `zone` (or nothing) on top of the others."""
        if self.selected_artist is not None:
            self.selected_artist.remove()
            self.selected_artist = None
        if zone is not None:
            self.selected_artist = self.ax.add_patch(PathPatch(
                polygon_path(zone["geometry"]), fill=False, edgecolor="red", linewidth=2.5,
                zorder=5))
        self.canvas.draw_idle()

    def zone_at(self, x, y):
        """The zone containing the map point (x, y), or None."""
        point = Point(x, y)
        return next((z for z in self.zones or [] if z["geometry"].contains(point)), None)

    def redraw_detection(self):
        """Show the last detection as pixels or zones (or hide it), with its legend."""
        if self.legend is not None:
            self.legend.remove()
            self.legend = None
        zones = self.display == "zones" and self.zones is not None
        shown = self.visible and self.classes is not None
        self.prediction_view.set_visible(shown and not zones)
        if self.zone_artist is not None:
            self.zone_artist.set_visible(shown and zones)
        if self.selected_artist is not None:
            self.selected_artist.set_visible(shown and zones)
        if shown:
            handles = (zone_legend(self.zones) if zones
                       else class_legend(class_shares(self.classes, len(CLASS_NAMES))))
            self.legend = self.ax.legend(handles=handles, loc="upper right",
                                         title="Prediction", framealpha=0.8)
        self.canvas.draw_idle()

    def show_detection(self, visible):
        self.visible = visible
        self.redraw_detection()

    def clear_detection(self):
        self.classes = self.transform = None
        self.set_zones(None)

    def set_opacity(self, value):
        self.opacity = value
        self.prediction_view.set_alpha(value)
        if self.zone_artist is not None:
            self.zone_artist.set_facecolor(zone_colours(self.zones, value))
        self.canvas.draw_idle()

    def render(self):
        if not self.bounds:
            return
        x0, x1 = sorted(self.ax.get_xlim())
        y0, y1 = sorted(self.ax.get_ylim())
        res = (x1 - x0) / max(self.ax.bbox.width, 1)  # metres per screen pixel
        # Previews are still sharp enough up to 2x enlargement.
        if res >= PREVIEW_RES / 2:
            image, extent = self.from_previews(x0, y0, x1, y1, res)
            source = "previews"
        else:
            image, extent = self.from_tiles(x0, y0, x1, y1, max(res, self.native_res))
            source = "full-resolution files"
        if image is None:
            self.view.set_visible(False)
        else:
            self.view.set_data(image)
            self.view.set_extent(extent)
            self.view.set_visible(True)
        self.on_source(f"{res:.2f} m/screen pixel, from {source}")
        self.canvas.draw_idle()


def flight_tiles(flight):
    """Aerial tiles of `flight` (a key of FLIGHTS) on disk."""
    return sorted(FLIGHTS[flight]["dir"].glob("*.tif"))


class ViewerWindow(QMainWindow):
    """The map, with a sidebar to choose the imagery and the model and to run them."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Urban tree planting, Quebec")
        self.resize(1300, 900)
        self.model = self.device = None
        self.loaded_model = None  # file of self.model

        self.source = QLabel()
        self.statusBar().addPermanentWidget(self.source)
        self.map = MapView(self.set_status, self.source.setText)
        self.map.on_click = self.click_zone
        map_panel = QWidget()
        map_layout = QVBoxLayout(map_panel)
        map_layout.setContentsMargins(0, 0, 0, 0)
        map_layout.addWidget(NavigationToolbar2QT(self.map.canvas, map_panel))
        map_layout.addWidget(self.map.canvas)

        self.imagery = QComboBox()
        for flight in FLIGHTS:
            n = len(flight_tiles(flight))
            if n:
                self.imagery.addItem(f"{flight} ({n} tiles)", flight)
        self.imagery.currentIndexChanged.connect(self.load_imagery)
        self.models = QComboBox()
        # Model files in data/models/, best.pt first.
        for path in sorted(MODELS_DIR.glob("*.pt"), key=lambda p: (p.name != "best.pt", p.name)):
            self.models.addItem(path.name, path)
        self.models.currentIndexChanged.connect(
            lambda: self.set_status(f"Model {self.models.currentText()}: used at the next detection"))
        self.tta = QCheckBox("Test-time augmentation (8x slower)")
        self.tta.setToolTip("Average the prediction over the 8 flips and rotations of the image")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(60)
        self.opacity.valueChanged.connect(lambda v: self.map.set_opacity(v / 100))
        self.map.set_opacity(0.6)
        detect = QPushButton("Detect on visible area")
        detect.clicked.connect(self.detect)
        self.display = QComboBox()
        self.display.addItem("Pixels (classes)", "pixels")
        self.display.addItem("Plantable zones", "zones")
        self.display.setToolTip("Zones merge the connected plantable pixels, smooth their edges "
                                "and drop the tiny ones, and include the trees inside them or "
                                "on their edge; click a zone for its stats")
        self.display.currentIndexChanged.connect(self.set_display)
        self.zone_info = QLabel("Click a zone for its stats")
        self.zone_info.setWordWrap(True)
        self.show_detection = QCheckBox("Show detection")
        self.show_detection.setChecked(True)
        self.show_detection.toggled.connect(self.map.show_detection)
        export = QPushButton("Export figure")
        export.setToolTip(f"Save the view as PNG and PDF ({EXPORT_DPI} dpi) in {FIGURES_DIR}")
        export.clicked.connect(self.export)

        sidebar = QWidget()
        sidebar.setFixedWidth(280)
        form = QFormLayout(sidebar)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.addRow("Imagery", self.imagery)
        form.addRow("Model", self.models)
        form.addRow(self.tta)
        form.addRow(detect)
        form.addRow("Display", self.display)
        form.addRow("Prediction opacity", self.opacity)
        form.addRow(self.show_detection)
        form.addRow(self.zone_info)
        form.addRow(export)

        splitter = QSplitter()
        splitter.addWidget(map_panel)
        splitter.addWidget(sidebar)
        splitter.setStretchFactor(0, 1)
        self.setCentralWidget(splitter)
        if self.imagery.count():
            self.load_imagery()
        else:
            self.set_status("No aerial imagery on disk: run src/download/imagery.py first")

    def set_status(self, text):
        self.statusBar().showMessage(text)
        print(text)

    def busy(self, text):
        """Show `text` and a wait cursor before a long computation (undone by done())."""
        self.set_status(text)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()

    def done(self, text):
        QApplication.restoreOverrideCursor()
        self.set_status(text)

    def load_imagery(self):
        flight = self.imagery.currentData()
        self.busy(f"Loading {flight}...")

        def progress(done, total):
            self.statusBar().showMessage(f"Loading {flight}: preview {done}/{total} "
                                         "(built once, then cached)")
            QApplication.processEvents()
        try:
            self.map.load(flight_tiles(flight), progress)
        except Exception as error:
            traceback.print_exc()
            self.done(f"Loading {flight} failed: {error}")
            return
        self.done(f"{flight}: {len(self.map.bounds)} tiles")

    def detect(self):
        """Run the chosen model on the visible area and show the predicted classes.

        They stay in place while panning, until the next detection.
        """
        x0, y0, x1, y1 = self.map.view_bounds()
        area = (x1 - x0) * (y1 - y0)
        if area <= 0:
            self.set_status("Detection: no imagery in view")
            return
        if area > MAX_DETECT_AREA:
            self.set_status(f"Detection: zoom in, the view is {area / 1e6:.0f} km² "
                            f"(at most {MAX_DETECT_AREA / 1e6:.0f} km²)")
            return
        path = self.models.currentData()
        if path is None:
            self.set_status(f"Detection: no model file in {MODELS_DIR}")
            return
        tta = self.tta.isChecked()
        self.busy(f"Detecting on {area / 1e6:.2f} km² with {path.name}"
                  f"{' and TTA' if tta else ''}...")
        try:
            # Imported here: torch is slow to load and not needed just to browse.
            from model.predict import load_model, predict_image
            if self.loaded_model != path:
                self.model, self.device = load_model(path)
                self.loaded_model = path
            # The model was trained on images averaged down to RESOLUTION.
            image, transform = self.map.read_tiles(x0, y0, x1, y1, RESOLUTION, Resampling.average)
            classes = predict_image(self.model, self.device, image, tta)
            classes = np.ma.masked_where(~image.any(0), classes)  # no imagery: transparent
            shares = self.map.show_classes(classes, transform)
            self.zone_info.setText("Click a zone for its stats")
            if self.map.display == "zones":
                self.map.set_zones(plantable_zones(classes, transform))
        except Exception as error:  # an exception escaping a Qt slot would end the app
            traceback.print_exc()
            self.done(f"Detection failed: {error}")
            return
        self.done(f"Detected on {area / 1e6:.2f} km² with {path.name}{' and TTA' if tta else ''}: "
                  f"{shares[1]:.0%} plantable")

    def set_display(self):
        """Show the last detection as pixels or zones, grouping the zones the first time."""
        self.map.display = self.display.currentData()
        if self.map.display == "zones" and self.map.classes is not None and self.map.zones is None:
            self.busy("Grouping the plantable pixels into zones...")
            try:
                self.map.set_zones(plantable_zones(self.map.classes, self.map.transform))
            except Exception as error:
                traceback.print_exc()
                self.done(f"Zones failed: {error}")
                return
            zones = self.map.zones
            self.done(f"{len(zones)} plantable zones, {sum(z['area'] for z in zones):,.0f} m²")
        self.map.redraw_detection()

    def click_zone(self, x, y):
        """Select the zone under a click and show its stats in the sidebar."""
        if self.map.display != "zones" or not self.map.zones:
            return
        zone = self.map.zone_at(x, y)
        self.map.select_zone(zone)
        if zone is None:
            self.zone_info.setText("Click a zone for its stats")
            return
        rank = self.map.zones.index(zone) + 1
        area, shares = zone["area"], zone["shares"]
        classes = "\n".join(f"  {name}: {share:.0%} ({share * area:,.0f} m²)"
                            for name, share in zip(CLASS_NAMES, shares))
        self.zone_info.setText(f"Zone {rank} of {len(self.map.zones)} (by surface)\n"
                               f"Surface: {area:,.0f} m²\n"
                               f"Tree cover: {shares[TREE]:.0%}\n"
                               f"Predicted classes inside:\n{classes}")

    def export(self):
        """Save the visible area as a figure for the poster, in data/figures/.

        The aerial image is re-read at about EXPORT_PIXELS pixels wide. The
        detection is added (at the chosen opacity) when it is shown and covers
        the whole view.
        """
        view = x0, y0, x1, y1 = self.map.view_bounds()
        if x1 <= x0 or y1 <= y0:
            self.set_status("Export: no imagery in view")
            return
        self.busy("Exporting...")
        res = max(self.map.native_res, (x1 - x0) / EXPORT_PIXELS)
        if res >= PREVIEW_RES:
            image, extent = self.map.from_previews(*view, res)
        else:
            image, extent = self.map.from_tiles(*view, res, Resampling.average)
        # No imagery (black) is transparent rather than black on the poster.
        image = np.dstack([image, np.where(image.any(-1), 255, 0).astype(np.uint8)])

        classes = classes_extent = zones = None
        prediction = self.map.prediction_view
        if self.map.visible and self.map.classes is not None:
            left, right, bottom, top = prediction.get_extent()
            if left <= x0 and right >= x1 and bottom <= y0 and top >= y1:
                if self.map.display == "zones" and self.map.zones is not None:
                    zones = self.map.zones
                else:
                    classes = prediction.get_array()
                    classes_extent = (left, right, bottom, top)

        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = FIGURES_DIR / f"view_{x0:.0f}_{y0:.0f}_{(x1 - x0) / 1000:.1f}km"
        save_figure(path, view, image, extent, classes, classes_extent, self.opacity.value() / 100,
                    zones)
        self.done(f"Exported {path}.png and .pdf")


def main():
    app = QApplication(sys.argv)
    window = ViewerWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
