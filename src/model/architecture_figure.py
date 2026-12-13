"""Figure of the model v2 architecture (U-Net with a ResNet-50 encoder), in French, for the poster.

Usage: python src/model/architecture_figure.py [model]

Draws the input aerial patch, the encoder layers and decoder blocks with the
size of their feature maps (at the 256 x 256 training patch size), the skip
connections, the head, and the model's prediction on the patch as output.
`model` is a model file (data/models/model_v2.pt by default). Saved to
data/figures/model_v2_architecture.png (300 dpi) and .pdf, with a transparent
background and large text.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from rasterio.windows import Window

from common import COLOURS, DATA_DIR, DATASET_DIR, MODELS_DIR
from model.predict import load_model, predict_image

FIGURE_PATH = DATA_DIR / "figures" / "model_v2_architecture"
# Input patch: a street with lawns and trees, in a 2021 dataset tile.
TILE, ROW, COL = "2021_CMQ_245-5187.tif", 280, 1290
CLASS_NAMES_FR = ["arbre", "plantable", "non plantable", "eau"]

ENCODER_COLOUR, DECODER_COLOUR, HEAD_COLOUR = "#3b6ea8", "#e08a2c", "#7b4fa0"
TEXT, SKIP = "#222222", "#8a8a8a"
FONT, SMALL, TITLE = 15, 14, 18  # font sizes, in points
DX, DY = 1.55, 1.48  # spacing of the boxes, in data units
IMAGE = 3.6          # side of the input and output images
BOTTOM = -1.05       # bottom of the images: they grow upwards
INCH = 0.5           # figure inches per data unit


def level(side):
    """y of a feature map: 0 at 256 px, lower when smaller."""
    return -np.log2(256 / side) * DY


def draw(patch, prediction):
    """Figure of the architecture, with `patch` as input and `prediction` as output."""
    fig, ax = plt.subplots()
    ax.set_axis_off()
    ax.set_aspect("equal")

    def box(x, side, channels, colour, name, shift=0.0):
        """Box of a feature map, width and height on a log scale of its channels and size."""
        w, h = 0.3 + 0.08 * np.log2(channels / 4), 0.3 + 0.13 * np.log2(side / 8)
        y = level(side)
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.05", facecolor=colour,
                                    edgecolor="none", zorder=3))
        ax.text(x + shift, y + h / 2 + 0.1, f"{name}\n{channels} × {side}²", ha="center",
                va="bottom", fontsize=FONT, color=TEXT, linespacing=1.15, zorder=4)
        return x, y, w, h

    def arrow(start, end, colour=TEXT, dashed=False, corner=None):
        """Arrow from start to end, with a right angle: 'down' first or 'across' first."""
        style = {None: "arc3", "down": "angle,angleA=-90,angleB=180,rad=0",
                 "across": "angle,angleA=0,angleB=-90,rad=0"}[corner]
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=20,
                                     color=colour, linewidth=2.2,
                                     linestyle=(0, (4, 3)) if dashed else "-",
                                     connectionstyle=style, zorder=2, shrinkA=0, shrinkB=0))

    def image(x, data, title, caption, **kwargs):
        ax.imshow(data, extent=(x - IMAGE / 2, x + IMAGE / 2, BOTTOM, BOTTOM + IMAGE),
                  zorder=3, **kwargs)
        ax.text(x, BOTTOM + IMAGE + 0.1, caption, ha="center", va="bottom", fontsize=FONT,
                color=TEXT)
        ax.text(x, BOTTOM + IMAGE + 0.68, title, ha="center", va="bottom", fontsize=FONT + 1,
                fontweight="bold", color=TEXT)

    image(0, patch.transpose(1, 2, 0), "Entrée", "image RVB 3 × 256²")

    # Encoder, going down: each layer halves the size.
    x = IMAGE / 2 + 0.6
    enc = []
    for i, (name, channels, side) in enumerate([("conv 7×7", 64, 128), ("étape 1", 256, 64),
                                                ("étape 2", 512, 32), ("étape 3", 1024, 16),
                                                ("étape 4", 2048, 8)]):
        x += DX
        # Labels nudged right, clear of the arrow coming down on their left (not
        # the last one, which has the arrow going up to bloc 1 on its right).
        enc.append(box(x, side, channels, ENCODER_COLOUR, name, shift=0.3 if i < 4 else 0))
    sources = [(0, BOTTOM + IMAGE / 2, IMAGE, IMAGE)] + enc[:-1]
    for (x0, y0, w0, h0), (x1, y1, w1, h1) in zip(sources, enc):
        arrow((x0, y0 - h0 / 2), (x1 - w1 / 2, y1), corner="down")

    # Decoder, going up: each block doubles the size.
    dec = []
    for i, (channels, side) in enumerate([(256, 16), (128, 32), (64, 64), (32, 128), (16, 256)]):
        x += DX
        dec.append(box(x, side, channels, DECODER_COLOUR, f"bloc {i + 1}"))
    for (x0, y0, w0, h0), (x1, y1, w1, h1) in zip(enc[-1:] + dec[:-1], dec):
        arrow((x0 + w0 / 2, y0), (x1, y1 - h1 / 2), corner="across")

    # Skip connections, from each encoder layer to the decoder block of the same size.
    for (x0, y0, w0, h0), (x1, y1, w1, h1) in zip(enc[3::-1], dec[:4]):
        arrow((x0 + w0 / 2, y0), (x1 - w1 / 2, y1), colour=SKIP, dashed=True)

    # Segmentation head and output.
    x += DX * 1.75
    head = box(x, 256, 4, HEAD_COLOUR, "tête\nconv 3×3")
    arrow((dec[-1][0] + dec[-1][2] / 2, 0), (x - head[2] / 2, 0))
    x += DX * 1.3 + IMAGE / 2
    arrow((head[0] + head[2] / 2, 0), (x - IMAGE / 2, 0))
    ax.text((head[0] + head[2] / 2 + x - IMAGE / 2) / 2, 0.12, "argmax", ha="center",
            va="bottom", fontsize=SMALL, color=TEXT)
    image(x, prediction, "Sortie", "classe par pixel", cmap=ListedColormap(COLOURS),
          vmin=-0.5, vmax=len(COLOURS) - 0.5, interpolation="nearest")

    # Titles, key and legend.
    ax.text(enc[2][0], 0.3, "Encodeur ResNet-50\n(préentraîné sur ImageNet)", ha="center",
            va="bottom", fontsize=TITLE, fontweight="bold", color=ENCODER_COLOUR,
            linespacing=1.15)
    ax.text((dec[1][0] + dec[2][0]) / 2, 0.3, "Décodeur U-Net", ha="center", va="bottom",
            fontsize=TITLE, fontweight="bold", color=DECODER_COLOUR)
    ax.text(-IMAGE / 2, level(8) - 0.3,
            "Boîtes : canaux × taille²\n"
            "Étapes 1 à 4 : 3, 4, 6 et 3 blocs\n"
            "   bottleneck de 3 convolutions,\n"
            "   49 couches avec la conv 7×7\n"
            "Blocs : suréchantillonnage ×2,\n"
            "   concaténation, 2 × conv 3×3\n"
            "32,5 M de paramètres",
            ha="left", va="bottom", fontsize=SMALL, color=TEXT, linespacing=1.4)
    handles = [Patch(color=c, label=n) for c, n in zip(COLOURS, CLASS_NAMES_FR)]
    handles.append(plt.Line2D([], [], color=SKIP, linestyle=(0, (4, 3)), linewidth=2.2,
                              label="connexion\nde saut"))
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=FONT,
              labelcolor=TEXT, handlelength=1.6, borderaxespad=0)

    # Size the figure from the drawing, so the text keeps its size in points.
    x0, x1 = -IMAGE / 2 - 0.1, x + IMAGE / 2 + 0.1
    y0, y1 = level(8) - 0.5, BOTTOM + IMAGE + 1.45
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    fig.set_size_inches((x1 - x0) * INCH, (y1 - y0) * INCH)
    fig.subplots_adjust(0, 0, 1, 1)
    return fig


def main(model_path=MODELS_DIR / "model_v2.pt"):
    with rasterio.open(DATASET_DIR / "images" / TILE) as src:
        patch = src.read(window=Window(COL, ROW, 256, 256))
    model, device = load_model(model_path)
    fig = draw(patch, predict_image(model, device, patch))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(f"{FIGURE_PATH}{suffix}", dpi=300, bbox_inches="tight", transparent=True)
    print(f"Saved {FIGURE_PATH}.png and .pdf")


if __name__ == "__main__":
    main(*sys.argv[1:])
