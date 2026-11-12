"""Train the land cover segmentation model on the dataset built by prepare_dataset.py.

Usage: python src/train.py

A U-Net with an ImageNet-pretrained ResNet-18 encoder learns to predict the 4
classes (tree, plantable, not plantable, water) from RGB only, so that it can
later run on other imagery. To that end, every image has its colours matched
to REFERENCE (see match_colours), here and in predict.py, and training adds
strong colour, blur and noise changes. Tiles are split by 2 km blocks into train,
validation and test sets, so that neighbouring (and thus similar) areas never
end up on both sides. Each epoch trains on random patches with flips,
rotations and colour changes, then reports the IoU of each class on fixed
validation patches. The best model is saved to data/models/.
"""
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import rasterio
import segmentation_models_pytorch as smp
import torch
import torchvision.transforms.functional as TF
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset

from prepare_dataset import CLASSES, DATASET_DIR, IGNORE

MODELS_DIR = DATASET_DIR.parent / "models"
CLASS_NAMES = ["tree", "plantable", "not plantable", "water"]

PATCH = 256              # patch side in pixels (128 m at 0.5 m)
BATCH_SIZE = 8           # fits in the 2 GB of a GeForce MX150
EPOCHS = 30
PATCHES_PER_EPOCH = 4000
VAL_PATCHES_PER_TILE = 8
LEARNING_RATE = 1e-3
WORKERS = 4
BLOCK_KM = 2             # tiles are split into train/val/test by blocks of this size
SPLIT = {"val": 0.15, "test": 0.15}  # rest is train

# ImageNet statistics, expected by the pretrained encoder.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

# Mean and standard deviation of the red, green and blue of the 2021 training
# imagery, which every image is matched to (see match_colours).
REFERENCE = {"mean": np.array([112.8, 110.8, 89.5]), "std": np.array([56.2, 49.3, 46.5])}


def split_of(name):
    """Return 'train', 'val' or 'test' for a tile named like 2021_CMQ_239-5185.tif.

    Tiles are 1 km squares named by their km coordinates; all the tiles of a
    BLOCK_KM block go to the same split, chosen by a hash so it never changes.
    """
    x, y = map(int, Path(name).stem.split("_")[-1].split("-"))
    block = f"{x // BLOCK_KM}-{y // BLOCK_KM}"
    value = int(hashlib.md5(block.encode()).hexdigest(), 16) % 1000 / 1000
    if value < SPLIT["val"]:
        return "val"
    if value < SPLIT["val"] + SPLIT["test"]:
        return "test"
    return "train"


def tiles(split):
    return [p.name for p in sorted((DATASET_DIR / "images").glob("*.tif"))
            if split_of(p.name) == split]


def colour_stats(image):
    """Mean and standard deviation of each band over the non-black pixels of `image`."""
    pixels = image[:, image.any(0)].astype(np.float32)
    if pixels.shape[1] == 0:
        return REFERENCE["mean"], REFERENCE["std"]
    return pixels.mean(1), pixels.std(1) + 1e-6


def match_colours(image, stats=None):
    """Return `image` (uint8, bands first) with the colours of REFERENCE.

    Each band is shifted and scaled so that its mean and standard deviation
    become those of the training imagery, using `stats` (from colour_stats)
    or those of the image itself. Imagery from another flight can be much
    darker or bluer; this undoes most of it. Black (NoData) pixels stay black.
    """
    mean, std = colour_stats(image) if stats is None else stats
    scale = (REFERENCE["std"] / std)[:, None, None]
    out = (image - mean[:, None, None]) * scale + REFERENCE["mean"][:, None, None]
    out = np.clip(out, 1, 255).astype(np.uint8)
    out[:, ~image.any(0)] = 0
    return out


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
    image = (torch.from_numpy(image).float() / 255 - MEAN) / STD
    return image, torch.from_numpy(labels).long()


class RandomPatches(Dataset):
    """Random augmented patches from the given tiles; `length` patches per epoch."""

    def __init__(self, names, length):
        self.names, self.length = names, length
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
        return augment_colours(image, rng), labels


def augment_colours(image, rng):
    """Randomly change the colours, sharpness and noise of a normalized image.

    Other imagery (other years, cameras, seasons) looks different, even after
    match_colours; this keeps the model from relying on the exact look of the
    2021 flight.
    """
    rgb = image * STD + MEAN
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
    return (rgb.clamp(0, 1) - MEAN) / STD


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


def create_model(pretrained=True):
    return smp.Unet("resnet18", encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=len(CLASSES))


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


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tiles, val_tiles = tiles("train"), tiles("val")
    print(f"Device: {device}. Tiles: {len(train_tiles)} train, {len(val_tiles)} validation, "
          f"{len(tiles('test'))} test (kept aside)")

    train_loader = DataLoader(RandomPatches(train_tiles, PATCHES_PER_EPOCH),
                              batch_size=BATCH_SIZE, num_workers=WORKERS, drop_last=True)
    val_loader = DataLoader(FixedPatches(val_tiles), batch_size=BATCH_SIZE,
                            num_workers=WORKERS)
    model = create_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, total_steps=EPOCHS * len(train_loader))
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best = -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        start, total = time.time(), 0.0
        for image, labels in train_loader:
            image, labels = image.to(device), labels.to(device)
            loss = loss_fn(model(image), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        iou = evaluate(model, val_loader, device)
        scores = ", ".join(f"{n} {v:.3f}" for n, v in zip(CLASS_NAMES, iou))
        print(f"Epoch {epoch}/{EPOCHS}: loss {total / len(train_loader):.3f}, "
              f"val mIoU {iou.mean():.3f} ({scores}), {time.time() - start:.0f} s")
        if iou.mean() > best:
            best = iou.mean()
            torch.save(model.state_dict(), MODELS_DIR / "best.pt")
            print(f"  saved {MODELS_DIR / 'best.pt'}")


if __name__ == "__main__":
    train()
