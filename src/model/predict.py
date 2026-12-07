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
    """Return the trained model and the device it runs on."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(pretrained=False)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval(), device


def starts(size):
    """Window start positions covering `size` pixels with OVERLAP."""
    if size <= WINDOW:
        return [0]
    positions = list(range(0, size - WINDOW, WINDOW - OVERLAP))
    return positions + [size - WINDOW]


@torch.no_grad()
def predict_image(model, device, image):
    """Return the predicted class of each pixel of an RGB uint8 image (3, rows, cols)."""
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
            probs[:, row:row + WINDOW, col:col + WINDOW] += model(window).softmax(1)[0].cpu()
    return probs.argmax(0).numpy().astype(np.uint8)[:rows, :cols]
