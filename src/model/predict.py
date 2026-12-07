"""Run the trained model on an image of any size.

The image first has its colours matched to the training imagery, then is
cut into overlapping windows; the class probabilities of the windows are
averaged where they overlap, which avoids visible seams.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import torch

from common import CLASSES, MODELS_DIR, create_model, match_colours, to_tensor

WINDOW = 512   # window side in pixels, a multiple of 32 as the U-Net needs
OVERLAP = 64   # pixels shared by neighbouring windows


def load_model(path=MODELS_DIR / "best.pt", device=None):
    """Return the trained model and the device it runs on.

    Model files hold {"encoder", "state_dict"}; the first model (model-v1)
    only holds the state dict of a ResNet-18 U-Net.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(path, map_location=device, weights_only=True)
    if "state_dict" not in saved:
        saved = {"encoder": "resnet18", "state_dict": saved}
    model = create_model(saved["encoder"], pretrained=False)
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval(), device


def starts(size):
    """Window start positions covering `size` pixels with OVERLAP."""
    if size <= WINDOW:
        return [0]
    positions = list(range(0, size - WINDOW, WINDOW - OVERLAP))
    return positions + [size - WINDOW]


def window_probs(model, window, tta):
    """Class probabilities of a batch of windows; with `tta`, averaged over the 8 flips and rotations."""
    if not tta:
        return model(window).softmax(1)
    probs = 0
    for k in range(4):
        for flip in (False, True):
            x = torch.rot90(window, k, (2, 3))
            x = x.flip(3) if flip else x
            p = model(x).softmax(1)
            p = p.flip(3) if flip else p
            probs = probs + torch.rot90(p, -k, (2, 3))
    return probs / 8


@torch.no_grad()
def predict_image(model, device, image, tta=False):
    """Return the predicted class of each pixel of an RGB uint8 image (3, rows, cols).

    The image must have RESOLUTION pixels (resample it first otherwise). `tta`
    averages the 8 flips and rotations of every window, 8 times slower.
    """
    _, rows, cols = image.shape
    image = match_colours(image)
    # Pad small images up to a full window.
    pad_rows, pad_cols = max(0, WINDOW - rows), max(0, WINDOW - cols)
    image = np.pad(image, ((0, 0), (0, pad_rows), (0, pad_cols)), mode="reflect")
    tensor = to_tensor(image)
    probs = torch.zeros(len(CLASSES), *tensor.shape[1:])
    for row in starts(tensor.shape[1]):
        for col in starts(tensor.shape[2]):
            window = tensor[:, row:row + WINDOW, col:col + WINDOW].unsqueeze(0).to(device)
            probs[:, row:row + WINDOW, col:col + WINDOW] += window_probs(model, window, tta)[0].cpu()
    return probs.argmax(0).numpy().astype(np.uint8)[:rows, :cols]
