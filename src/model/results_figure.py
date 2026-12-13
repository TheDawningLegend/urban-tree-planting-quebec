"""Images of model predictions on the 2021 imagery, for the poster.

Usage: python src/model/results_figure.py [model]

`model` is a model file (data/models/model_v2.pt by default). For each square
of EXAMPLES (downtown, a business complex, shopping-centre parking lots and a
suburb of Quebec City), saves the aerial image (a JPEG at 12 cm, coarser for squares over MAX_PIXELS) and the prediction
(with TTA) as two separate PNGs, without title or legend, into
data/figures/results/, and a third PNG (transparent) with the share of each
class in the prediction, as the viewer's legend shows it. The prediction is computed on a larger area so the
square's edges have context, and enlarged 4 times (nearest) so it stays sharp
on the poster.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.enums import Resampling
from rasterio.merge import merge

from common import AERIAL_DIR, COLOURS, DATA_DIR, DATASET_DIR, MODELS_DIR, split_of
from model.predict import load_model, predict_image

RESULTS_DIR = DATA_DIR / "figures" / "results"
# Name, centre (east, north) in EPSG:2949 and side in metres of each square.
EXAMPLES = [("centre_ville", 249500, 5186350, 300),
            ("complexe", 242760, 5187650, 700),
            ("stationnements", 243720, 5188400, 300),
            ("banlieue", 241450, 5192450, 300)]
MARGIN = 64  # m of context around the square for the prediction
ZOOM = 4     # the 0.5 m prediction is saved with each pixel as ZOOM x ZOOM
MAX_PIXELS = 2500  # widest aerial image saved, so the files stay easy to open
CLASS_NAMES_FR = ["arbre", "plantable", "non plantable", "eau"]
TEXT = "#222222"
SMALL = 14  # font size of the shares, in points, as in architecture_figure.py


def mosaic(folder, bounds, resolution):
    """RGB image (3, rows, cols) of the 2021 tiles of `folder` over `bounds`."""
    paths = [p for p in sorted(folder.glob("2021_CMQ_*.tif")) if overlaps(p.stem, bounds)]
    image, _ = merge(paths, bounds=bounds, res=resolution, indexes=[1, 2, 3],
                     resampling=Resampling.bilinear)
    return image


def overlaps(stem, bounds, margin=0.5):
    """Whether the 1 km tile named `stem` (…_x-y) touches `bounds`."""
    x, y = (int(v) * 1000 for v in stem.split("_")[-1].split("-"))
    left, bottom, right, top = bounds
    return x - margin < right and x + 1000 + margin > left and y - margin < top and y + 1000 + margin > bottom


def save_shares(path, predicted):
    """Legend of the classes with their share of `predicted`, as in the viewer, on 2 columns."""
    shares = np.bincount(predicted.ravel(), minlength=len(COLOURS)) / predicted.size
    handles = [Patch(color=c, label=f"{n} ({s:.0%})".replace("%", " %"))
               for c, n, s in zip(COLOURS, CLASS_NAMES_FR, shares)]
    fig = plt.figure(figsize=(4, 0.8))
    fig.legend(handles=handles, loc="center", ncol=2, frameon=False, fontsize=SMALL,
               labelcolor=TEXT, handlelength=1.2, columnspacing=1.2)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)
    return shares


def main(model_path=MODELS_DIR / "model_v2.pt"):
    model, device = load_model(model_path)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, x, y, side in EXAMPLES:
        bounds = (x - side / 2, y - side / 2, x + side / 2, y + side / 2)
        tiles = [p.name for p in (DATASET_DIR / "images").glob("2021_CMQ_*.tif")
                 if overlaps(p.stem, bounds)]
        print(name, "tiles:", ", ".join(f"{t} ({split_of(t)})" for t in sorted(tiles)))

        image = mosaic(AERIAL_DIR, bounds, max(0.12, side / MAX_PIXELS)).transpose(1, 2, 0)
        Image.fromarray(image).save(RESULTS_DIR / f"{name}_image.jpg", quality=92)

        wide = (bounds[0] - MARGIN, bounds[1] - MARGIN, bounds[2] + MARGIN, bounds[3] + MARGIN)
        predicted = predict_image(model, device, mosaic(DATASET_DIR / "images", wide, 0.5),
                                  tta=True)
        m = round(MARGIN / 0.5)
        predicted = predicted[m:-m, m:-m]
        shares = save_shares(RESULTS_DIR / f"{name}_shares.png", predicted)
        print("  ", ", ".join(f"{n} {s:.0%}" for n, s in zip(CLASS_NAMES_FR, shares)))
        predicted = predicted.repeat(ZOOM, 0).repeat(ZOOM, 1)
        plt.imsave(RESULTS_DIR / f"{name}_prediction.png", predicted,
                   cmap=ListedColormap(COLOURS), vmin=-0.5, vmax=len(COLOURS) - 0.5)
    print(f"Saved into {RESULTS_DIR}")


if __name__ == "__main__":
    main(*sys.argv[1:])
