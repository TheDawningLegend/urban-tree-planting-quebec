"""Show the model predictions next to the image and the labels.

Usage: python src/show_predictions.py

For a few validation tiles, shows an area of the image, its labels, the
model prediction and the pixels where they disagree, then prints how the
wrong pixels are spread between the classes. Figures are also saved to
data/predictions/.
"""
import random

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from predict import load_model, predict_image
from prepare_dataset import CLASSES, DATASET_DIR, IGNORE
from train import CLASS_NAMES, tiles

PREDICTIONS_DIR = DATASET_DIR.parent / "predictions"
EXAMPLES = 6     # number of validation tiles shown
AREA = 600       # side of the shown area in pixels (300 m at 0.5 m)
# tree, plantable, not plantable, water. Not plantable is gray rather than red,
# which colour-blind readers can't tell from the tree green.
COLOURS = ["#1a9641", "#fdd835", "#5c5c5c", "#2b83ba"]


def show_tile(name, model, device):
    """Plot one tile area; returns its confusion matrix (labels x predictions)."""
    with rasterio.open(DATASET_DIR / "images" / name) as src:
        image = src.read()
    with rasterio.open(DATASET_DIR / "labels" / name) as src:
        labels = src.read(1)
    predicted = predict_image(model, device, image)

    valid = labels != IGNORE
    n = len(CLASSES)
    confusion = np.bincount(labels[valid].astype(int) * n + predicted[valid], minlength=n * n)

    # Show the area with the most mistakes, where there is most to learn.
    wrong = (predicted != labels) & valid
    step = AREA // 2
    _, row, col = max((wrong[r:r + AREA, c:c + AREA].sum(), r, c)
                      for r in range(0, labels.shape[0] - AREA + 1, step)
                      for c in range(0, labels.shape[1] - AREA + 1, step))
    area = (slice(row, row + AREA), slice(col, col + AREA))

    cmap = ListedColormap(COLOURS)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5.6), layout="constrained")
    axes[0].imshow(np.moveaxis(image[:, area[0], area[1]], 0, -1))
    axes[0].set_title(f"Image — {name}")
    axes[1].imshow(np.ma.masked_equal(labels[area], IGNORE), cmap=cmap, vmin=0, vmax=n - 1,
                   interpolation="nearest")
    axes[1].set_title("Labels (CMQuébec land cover)")
    axes[2].imshow(predicted[area], cmap=cmap, vmin=0, vmax=n - 1, interpolation="nearest")
    axes[2].set_title("Model prediction")
    errors = np.where(wrong[area][..., None], np.array([255, 0, 255], np.uint8),
                      np.moveaxis(image[:, area[0], area[1]], 0, -1) // 2)
    axes[3].imshow(errors)
    axes[3].set_title(f"Errors in magenta ({wrong[area].sum() / valid[area].sum():.0%} of area)")
    for ax in axes:
        ax.set_axis_off()
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(COLOURS, CLASS_NAMES)],
               loc="lower center", ncol=n, frameon=False)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PREDICTIONS_DIR / f"{name[:-4]}.png", dpi=80)
    return confusion.reshape(n, n)


def show_predictions(seed=0):
    model, device = load_model()
    names = random.Random(seed).sample(tiles("val"), EXAMPLES)
    confusion = sum(show_tile(name, model, device) for name in names)
    wrong = confusion.sum() - np.trace(confusion)
    print(f"Wrong pixels on these {EXAMPLES} tiles: {wrong / confusion.sum():.1%}. Most common mistakes:")
    mistakes = [(confusion[t, p], t, p) for t in range(len(CLASSES))
                for p in range(len(CLASSES)) if t != p]
    for count, t, p in sorted(mistakes, reverse=True)[:5]:
        print(f"  {CLASS_NAMES[t]:>13} predicted as {CLASS_NAMES[p]:<13} {count / wrong:6.1%}")
    print(f"Figures saved to {PREDICTIONS_DIR}")
    plt.show()


if __name__ == "__main__":
    show_predictions()
