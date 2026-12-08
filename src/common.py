"""Paths, classes and helpers shared by the scripts.

Only numpy is imported at the top, so that the map viewer starts quickly;
torch is imported inside the functions that need it.
"""
import hashlib
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
AERIAL_DIR = DATA_DIR / "aerial_imagery"
LAND_COVER_DIR = DATA_DIR / "land_cover"
LAND_COVER_PATH = LAND_COVER_DIR / "cmquebec_couverturesol_v2_2021.tif"

# Aerial imagery flights used for training, by the prefix of their dataset
# tiles: the imagery project (PROJET field of the government index), the folder
# its tiles are downloaded to, the land cover year used as its labels and, if
# needed, its offset from the land cover in metres (east, north; see
# dataset/check_alignment.py and read_flight in dataset/prepare_dataset.py).
FLIGHTS = {
    "2021_CMQ": {"project": "2021_CMQ_12cm", "dir": AERIAL_DIR, "land_cover": 2021},
    "2025_IEQM": {"project": "2025_IEQM_ImageAeroportée_20cm",
                  "dir": DATA_DIR / "aerial_imagery_2025", "land_cover": 2024,
                  "offset": (0.2, -0.2)},  # median over 21 tiles (check_alignment.py)
    # Saguenay, outside the land cover: labelled with the INSPQ canopy instead,
    # which only tells tree from not tree (NOT_TREE). 3 km tiles over
    # Chicoutimi, Jonquière and La Baie, flown in June 2020 (leaves on).
    "2020_SAG": {"project": "2020_Decennal_20cm", "dir": DATA_DIR / "aerial_imagery_saguenay",
                 "canopy_rmr": "Saguenay", "area": (-71.6, 48.16, -70.4, 48.77),
                 "locations": ["257-5363", "260-5363", "263-5363", "257-5366", "260-5366",
                               "263-5366", "248-5360", "251-5360", "248-5363", "251-5363",
                               "275-5354", "275-5357"]},
    # A city never trained on ('held_out'): only used to test the model, on all
    # its tiles. The 2023 flight is leaf-off (28 April); the 2018 one is summer
    # (July) but only published as JPEG2000 (converted
    # to GeoTIFF by download/imagery.py), and is cut on the 2023 squares.
    "2023_SHE": {"project": "2023_Estrie_20cm", "dir": DATA_DIR / "aerial_imagery_sherbrooke",
                 "canopy_rmr": "Sherbrooke", "area": (-72.0, 45.35, -71.8, 45.45),
                 "locations": ["190-5025", "195-5025", "190-5030", "195-5030"], "held_out": True},
    "2018_SHE": {"project": "2018_Decennal_20cm", "format": "JPEG2000",
                 "dir": DATA_DIR / "aerial_imagery_sherbrooke_2018", "canopy_rmr": "Sherbrooke",
                 "area": (-72.0, 45.35, -71.8, 45.45), "locations": ["21E05_NO"],
                 "grid_of": "2023_SHE", "held_out": True},
}
TRAIN_FLIGHTS = [f for f, info in FLIGHTS.items() if not info.get("held_out")]
CANOPY_DIR = DATA_DIR / "canopy_cover"
DATASET_DIR = DATA_DIR / "dataset"
MODELS_DIR = DATA_DIR / "models"

# Pixel size in metres. Coarser than the 12 cm source so that the model can
# also run on other imagery (often 20 cm), and the dataset stays small.
RESOLUTION = 0.5

# Training classes, as {class: CMQuébec land cover codes} (see download/land_cover.py).
CLASSES = {
    0: [3, 15],              # tree: tree, hedge
    1: [12],                 # plantable: low vegetation, plus bare soil (see MINERAL)
    2: [1, 4, 5, 7, 11],     # not plantable: building, vehicle, objects, pool, impervious
    3: [6],                  # water
}
# Land cover code of mineral surfaces (gravel, bare soil, rock). Mostly gravel
# (parking lots, rail yards, infields), so not plantable, except bare soil
# inside the OpenStreetMap soil areas of data/osm/ (see download/osm.py).
MINERAL = 8
CLASS_NAMES = ["tree", "plantable", "not plantable", "water"]
# Not plantable is gray rather than red, which colour-blind readers can't tell
# from the tree green.
COLOURS = ["#1a9641", "#fdd835", "#5c5c5c", "#2b83ba"]
IGNORE = 255  # no imagery, no land cover, or unknown code
NOT_TREE = 254  # canopy labels: not a tree, but which other class is unknown

BLOCK_KM = 2             # tiles are split into train/val/test by blocks of this size
SPLIT = {"val": 0.15, "test": 0.15}  # rest is train

# ImageNet statistics, expected by the pretrained encoder.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Mean and standard deviation of the red, green and blue of the 2021 training
# imagery, which every image is matched to (see match_colours).
REFERENCE = {"mean": np.array([112.8, 110.8, 89.5]), "std": np.array([56.2, 49.3, 46.5])}


def land_cover_path(year):
    return LAND_COVER_DIR / f"cmquebec_couverturesol_v2_{year}.tif"


def flight_of(name):
    """Flight (key of FLIGHTS) of a dataset tile named like 2025_IEQM_239-5185.tif."""
    return Path(name).stem.rsplit("_", 1)[0]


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


def tiles(split, flights=None):
    """Names of the dataset tiles in `split` ('train', 'val', 'test', or None for all).

    Every flight has its tiles on the same 1 km grid, so a location is in the
    same split for all of them. `flights` (keys of FLIGHTS) keeps only those.
    """
    return [p.name for p in sorted((DATASET_DIR / "images").glob("*.tif"))
            if split in (None, split_of(p.name)) and (flights is None or flight_of(p.name) in flights)]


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


def to_tensor(image):
    """Normalized float tensor of an RGB uint8 image (3, rows, cols), as the encoder expects."""
    import torch
    return torch.from_numpy(((image / np.float32(255) - MEAN) / STD).astype(np.float32))


def create_model(encoder="resnet18", pretrained=True):
    """U-Net with the given encoder (ResNet-18 by default), ImageNet-pretrained if `pretrained`."""
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder, encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=len(CLASSES))
