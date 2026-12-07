"""Train the land cover segmentation model on the dataset built by dataset/prepare_dataset.py.

Usage: python src/model/train.py --out NAME.pt [--flights 2021_CMQ 2025_IEQM]
                                 [--encoder resnet18] [--resolution-aug] [--epochs 30]

A U-Net with an ImageNet-pretrained ResNet-18 encoder learns to predict the 4
classes (tree, plantable, not plantable, water) from RGB only, so that it can
later run on other imagery. To that end, every image has its colours matched
to REFERENCE (see match_colours in common.py), here and in predict.py, and
training adds strong colour, blur and noise changes. Tiles are split by 2 km
blocks into train, validation and test sets, so that neighbouring (and thus
similar) areas never end up on both sides. Each epoch trains on random
patches with flips, rotations and colour changes, then reports the IoU of
each class on fixed validation patches of each flight. The model with the
best mean of the flights' mIoU is saved to data/models/NAME.pt, with the
name of its encoder.

Flights labelled with the canopy only say tree or NOT_TREE: there the loss
only asks for a low tree probability (partial_loss), and validation only
scores the tree class; they are left out of the model selection.

--resolution-aug also blurs half of the patches as if they came from coarser
imagery (0.5 to 1.5 m) resampled to RESOLUTION, as predict.py is given.
"""
import argparse
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/, for the shared modules

import numpy as np
import rasterio
import torch
import torchvision.transforms.functional as TF
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset

from common import (CLASS_NAMES, CLASSES, DATASET_DIR, FLIGHTS, IGNORE, MEAN, MODELS_DIR, NOT_TREE, STD,
                    TRAIN_FLIGHTS,
                    colour_stats, create_model, match_colours, tiles, to_tensor)

PATCH = 256              # patch side in pixels (128 m at 0.5 m)
BATCH_SIZE = 8           # fits in the 2 GB of a GeForce MX150
EPOCHS = 30
PATCHES_PER_EPOCH = 4000
VAL_PATCHES_PER_TILE = 8
LEARNING_RATE = 1e-3
WORKERS = 4
COARSEST = 3            # resolution-aug: coarsest imagery simulated, in RESOLUTION pixels


def tile_stats(name):
    """colour_stats of a whole dataset tile, from a reduced read."""
    with rasterio.open(DATASET_DIR / "images" / name) as src:
        return colour_stats(src.read(out_shape=(3, src.height // 4, src.width // 4)))


def read_patch(name, row, col, stats):
    """Return the (image, labels) patch of a tile at (row, col), as uint8 arrays.

    The image is colour matched with `stats`, those of the whole tile, as
    predict.py does with whole images.
    """
    window = Window(col, row, PATCH, PATCH)
    with rasterio.open(DATASET_DIR / "images" / name) as src:
        image = src.read(window=window)
    with rasterio.open(DATASET_DIR / "labels" / name) as src:
        labels = src.read(1, window=window)
    return match_colours(image, stats), labels


def to_tensors(image, labels):
    return to_tensor(image), torch.from_numpy(labels).long()


class RandomPatches(Dataset):
    """Random augmented patches from the given tiles; `length` patches per epoch."""

    def __init__(self, names, length, resolution_aug=False):
        self.names, self.length, self.resolution_aug = names, length, resolution_aug
        self.stats = {name: tile_stats(name) for name in names}

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        rng = np.random.default_rng()
        name = self.names[rng.integers(len(self.names))]
        with rasterio.open(DATASET_DIR / "images" / name) as src:
            height, width = src.height, src.width
        image, labels = read_patch(name, rng.integers(height - PATCH + 1),
                                   rng.integers(width - PATCH + 1), self.stats[name])
        # Flips and rotations: aerial images have no "up".
        k = rng.integers(4)
        image, labels = np.rot90(image, k, (1, 2)), np.rot90(labels, k)
        if rng.random() < 0.5:
            image, labels = image[:, :, ::-1], labels[:, ::-1]
        image, labels = to_tensors(image.copy(), labels.copy())
        if self.resolution_aug and rng.random() < 0.5:
            image = augment_resolution(image, rng)
        return augment_colours(image, rng), labels


def augment_resolution(image, rng):
    """Make a normalized image look like coarser imagery resampled to RESOLUTION.

    It is averaged down by a random factor of 1 to COARSEST (0.5 to 1.5 m
    pixels), then interpolated back to its size, as predict.py receives
    imagery coarser than the training one.
    """
    size = image.shape[-1]
    small = max(8, round(size / rng.uniform(1, COARSEST)))
    image = torch.nn.functional.interpolate(image[None], size=small, mode="area")
    return torch.nn.functional.interpolate(image, size=size, mode="bilinear",
                                           align_corners=False)[0]


def augment_colours(image, rng):
    """Randomly change the colours, sharpness and noise of a normalized image.

    Other imagery (other years, cameras, seasons) looks different, even after
    match_colours; this keeps the model from relying on the exact look of the
    2021 flight.
    """
    mean, std = torch.from_numpy(MEAN), torch.from_numpy(STD)
    rgb = image * std + mean
    rgb = rgb * rng.uniform(0.6, 1.4)                                       # brightness
    rgb = (rgb - rgb.mean()) * rng.uniform(0.6, 1.4) + rgb.mean()           # contrast
    rgb = rgb * torch.from_numpy(rng.uniform(0.8, 1.2, 3)).float().view(3, 1, 1)  # colour cast
    grey = rgb.mean(0, keepdim=True)
    rgb = (rgb - grey) * rng.uniform(0.6, 1.4) + grey                       # saturation
    rgb = rgb.clamp(0, 1) ** rng.uniform(0.7, 1.4)                          # gamma
    if rng.random() < 0.3:                                                  # blur
        rgb = TF.gaussian_blur(rgb, kernel_size=7, sigma=float(rng.uniform(0.3, 1.5)))
    if rng.random() < 0.3:                                                  # noise
        rgb = rgb + torch.randn_like(rgb) * rng.uniform(0, 0.03)
    return (rgb.clamp(0, 1) - mean) / std


class FixedPatches(Dataset):
    """VAL_PATCHES_PER_TILE patches per tile at fixed positions, without augmentation."""

    def __init__(self, names, seed=0):
        rng = random.Random(seed)
        self.stats = {name: tile_stats(name) for name in names}
        self.patches = []
        for name in names:
            with rasterio.open(DATASET_DIR / "images" / name) as src:
                height, width = src.height, src.width
            self.patches += [(name, rng.randrange(height - PATCH + 1),
                              rng.randrange(width - PATCH + 1))
                             for _ in range(VAL_PATCHES_PER_TILE)]

    def __len__(self):
        return len(self.patches)

    def __getitem__(self, index):
        name, row, col = self.patches[index]
        return to_tensors(*read_patch(name, row, col, self.stats[name]))


def partial_loss(logits, labels):
    """Cross-entropy, where NOT_TREE pixels only count the probability of not being a tree.

    For them the loss is -log(1 - p(tree)): any of the other classes is right.
    """
    known = labels.masked_fill(labels == NOT_TREE, IGNORE)
    loss = torch.nn.functional.cross_entropy(logits, known, ignore_index=IGNORE, reduction="sum")
    not_tree = labels == NOT_TREE
    if not_tree.any():
        log_not_tree = logits[:, 1:].logsumexp(1) - logits.logsumexp(1)
        loss = loss - log_not_tree[not_tree].sum()
    return loss / (labels != IGNORE).sum().clamp(min=1)


@torch.no_grad()
def tree_iou(model, loader, device):
    """IoU of the tree class over the patches of `loader`, for tree / NOT_TREE labels."""
    model.eval()
    hits = union = 0
    for image, labels in loader:
        image, labels = image.to(device), labels.to(device)
        predicted = model(image).argmax(1) == 0
        valid, tree = labels != IGNORE, labels == 0
        hits += (predicted & tree & valid).sum().item()
        union += ((predicted | tree) & valid).sum().item()
    return np.array([hits / max(union, 1)])


@torch.no_grad()
def evaluate(model, loader, device):
    """Return the IoU of each class over all the patches of `loader`."""
    model.eval()
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long, device=device)
    for image, labels in loader:
        image, labels = image.to(device), labels.to(device)
        predicted = model(image).argmax(1)
        valid = labels != IGNORE
        confusion += torch.bincount(labels[valid] * len(CLASSES) + predicted[valid],
                                    minlength=len(CLASSES) ** 2).view(len(CLASSES), -1)
    confusion = confusion.double()
    intersection = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - intersection
    return (intersection / union.clamp(min=1)).cpu().numpy()


def train(out, flights=tuple(TRAIN_FLIGHTS), encoder="resnet18", resolution_aug=False,
          epochs=EPOCHS):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tiles = tiles("train", flights)
    val_tiles = {flight: tiles("val", [flight]) for flight in flights}
    print(f"Device: {device}. Encoder {encoder}, flights {', '.join(flights)}, "
          f"resolution augmentation {'on' if resolution_aug else 'off'}. Tiles: "
          f"{len(train_tiles)} train, {sum(map(len, val_tiles.values()))} validation, "
          f"{len(tiles('test', flights))} test (kept aside)")

    train_loader = DataLoader(RandomPatches(train_tiles, PATCHES_PER_EPOCH, resolution_aug),
                              batch_size=BATCH_SIZE, num_workers=WORKERS, drop_last=True,
                              persistent_workers=True)
    val_loaders = {flight: DataLoader(FixedPatches(names), batch_size=BATCH_SIZE,
                                      num_workers=WORKERS)
                   for flight, names in val_tiles.items()}
    model = create_model(encoder).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, total_steps=epochs * len(train_loader))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for image, labels in train_loader:
            image, labels = image.to(device), labels.to(device)
            loss = partial_loss(model(image), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        ious = {flight: (tree_iou if "canopy_rmr" in FLIGHTS[flight] else evaluate)(model, loader, device)
                for flight, loader in val_loaders.items()}
        score = np.mean([iou.mean() for flight, iou in ious.items()
                         if "canopy_rmr" not in FLIGHTS[flight]])
        print(f"Epoch {epoch}/{epochs}: loss {total / len(train_loader):.3f}, "
              f"val mIoU {score:.3f}, {time.time() - start:.0f} s")
        for flight, iou in ious.items():
            if "canopy_rmr" in FLIGHTS[flight]:
                print(f"  {flight}: tree IoU {iou[0]:.3f} (canopy labels)")
                continue
            scores = ", ".join(f"{n} {v:.3f}" for n, v in zip(CLASS_NAMES, iou))
            print(f"  {flight}: mIoU {iou.mean():.3f} ({scores})")
        if score > best:
            best = score
            torch.save({"encoder": encoder, "state_dict": model.state_dict()}, MODELS_DIR / out)
            print(f"  saved {MODELS_DIR / out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the land cover segmentation model.")
    parser.add_argument("--out", required=True, help="model file name in data/models/")
    parser.add_argument("--flights", nargs="+", default=TRAIN_FLIGHTS, choices=TRAIN_FLIGHTS)
    parser.add_argument("--encoder", default="resnet18")
    parser.add_argument("--resolution-aug", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    train(args.out, args.flights, args.encoder, args.resolution_aug, args.epochs)
