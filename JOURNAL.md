# Journal

What was done in the project, in order, and the problems met along the way.
Issue and PR numbers refer to GitHub.

## 2026-10-28 — Project setup

- Planned the data pipeline as issues #1 to #6: download the aerial imagery and
  the canopy rasters, reproject, resample, merge and check alignment.

## 2026-11-07 — Downloads

- **Canopy download (#2, PR #7).** INSPQ canopy rasters (1 m, with heights,
  EPSG:32198).
- **Aerial imagery download (#1, PR #8).** 2021_CMQ_12cm imagery of the Ville
  de Québec (RGB GeoTIFF, 12 cm, EPSG:2949, 1 km tiles), found through the
  MERN GeoServer WFS index. 551 tiles, about 107 GB.

## 2026-11-11 — Data cleanup

- **Missing tile (#9, PR #10).** A tile was missing in the middle of the city.
  - *Cause:* the city boundary, built from the boroughs, has holes where
    L'Ancienne-Lorette and Wendake are enclaved. Tile 2021_CMQ_239-5185 lies
    entirely inside L'Ancienne-Lorette, so it was never downloaded.
  - *Fix:* fill the holes of the boundary.
- **Only useful canopy tiles (#11, PR #12).** Canopy tiles that don't cover any
  aerial imagery are skipped, leaving 7 tiles.
  - *Problem:* one tile touched the imagery index only by a thin sliver, because
    the index footprints are slightly inaccurate.
  - *Fix:* shrink the imagery coverage by 0.0005° before testing overlap.
  - *Process:* this change was first made without an issue and PR. Since then,
    every change goes through an issue and a PR with a label, an assignee and a
    milestone.
- **Preview (#13, PR #14).** `main.py` was cleaned up to only show the aerial
  imagery preview with the canopy overlay. Previews are cached in
  `data/preview/`.

## 2026-11-11 — Model target and labels

- **Goal defined (#15).** Train a PyTorch model to find areas where trees can
  be planted, from RGB imagery only, so that it can later run on other imagery
  (other years, other cities). Legal and infrastructure constraints and
  air-pollution priority come later.
- **Canopy set aside.** The canopy only says where trees already are, not where
  they could go. It is kept for later prioritization (#3 stays open).
- **Labels: CMQuébec AI land cover 2021 (#16, PR #17).** 12 cm, CC-BY-NC-SA
  4.0, grouped into 4 classes:
  - tree: tree, hedge
  - plantable: low vegetation, mineral surface
  - not plantable: building, impervious surface, pool, vehicle, objects
  - water

  Download problems:
  - The zip takes about 3.5× its size once extracted. *Fix:* check disk space
    first and delete the zip after extraction.
  - The script re-downloaded the zip after it had been deleted. *Fix:* skip when
    the raster exists and the zip doesn't.
- **Training dataset (#18, PR #19).** Each aerial tile is resampled to 0.5 m
  (2000 × 2000 px), and the labels are put on the same grid: grouped first, then
  mode-resampled.
  - This replaced the plan of one common CRS and merged rasters, so #4 and #5
    were closed.
  - *Problem:* running the same script from PyCharm and from the terminal at
    the same time made the `.part` renames clash. The outputs were checked and
    were intact.
  - *Problem:* the label rebuild was once killed for lack of memory (11 GB RAM).
    It was restarted after freeing memory.

## 2026-11-11 — Label alignment (#6, #20, PR #21)

- `check_alignment.py` compares the greenness of the imagery with the
  vegetation labels and finds the best shift by cross-correlation.
- **Labels 0.96 m south of the imagery.** The land cover is tagged EPSG:32187
  (NAD83), but its coordinates are really NAD83(CSRS), like the imagery.
  Converting between the two datums moved every label about 1 m (2 pixels).
  - *Fix:* use the land cover coordinates as they are.
  - *Result:* median offset +0.12 m east, 0.00 m north.
- **rasterio quirk:** reprojecting from a `rasterio.band()` ignored the given
  `src_crs`. *Fix:* read the array and pass `src_crs` explicitly.

## 2026-11-11 — Training (#22, PR #23)

- **GPU setup** on the NVIDIA GeForce MX150 (2 GB):
  - The driver wasn't loading because of Secure Boot. *Fix:* enroll the MOK key
    with `mokutil --import`.
  - The latest PyTorch doesn't support this GPU. *Fix:* install torch from the
    cu126 index (see `requirements.txt`).
  - torchvision from PyPI didn't match the cu126 torch (`torchvision::nms does
    not exist`). *Fix:* install it from the cu126 index too.
  - fp16 is slow on this GPU, so training uses fp32.
- **Model:** U-Net with an ImageNet-pretrained ResNet-18 encoder
  (segmentation_models_pytorch).
  - Training: 256 px patches, batch 8, 30 epochs of 4000 patches, AdamW with
    OneCycleLR.
  - Augmentation: rotations, flips, brightness, contrast, colour cast.
- **Split:** by blocks of km tiles, hashed, 15% validation and 15% test.
  - *Problem:* with 3 km blocks, validation was unrepresentative (69% tree).
  - *Fix:* switched to 2 km blocks, giving 392 train, 70 validation and 89 test
    tiles.
- **Result:** best validation mIoU 0.889, at epoch 29. Training took about
  2.4 h (285 s per epoch).

## 2026-11-12 — Evaluation (#24, #25, PR #27, PR #28)

- **Prediction visualization (`show_predictions.py`).** Shows image, labels,
  prediction and errors on validation tiles. Findings:
  - The "mineral surface" class, grouped as plantable, includes gravel parking
    lots. The model calls them not plantable, which is arguably more correct.
    The grouping is worth revisiting.
  - Shorelines in the labels are straight lines, likely drawn by hand.
- **Test set (`evaluate.py`):** mIoU 0.884, pixel accuracy 0.946.
  - IoU per class: tree 0.942, plantable 0.823, not plantable 0.861,
    water 0.908.
- *Problem:* PR #28 was stacked on PR #27. Merging #27 with `--delete-branch`
  closed #28.
  - *Fix:* restore the branch, reopen #28, retarget it to `main` through the
    API (`gh pr edit` fails because of a GitHub Projects classic error), then
    merge.
  - *Lesson:* avoid stacked PRs, or merge the base first.

## 2026-11-12 — Other imagery (#26, PR #29)

- **Test data:** `evaluate_other_imagery.py` downloads 4 tiles of the 2025 IEQM
  imagery (20 cm, 3 km, RGB + infrared), which contain 11 test tiles.
  - The 2024 land cover was skipped for lack of disk space (about 10 GB
    extracted), so the 2025 imagery is compared with the 2021 labels. Real
    change since 2021 makes the score pessimistic.
  - *Problem:* one download broke midway (`IncompleteRead`). It was restarted;
    finished tiles are skipped.
  - The 2025 imagery lines up with the 2021 labels to within about 0.4 m, under
    one dataset pixel.
- **Result:** on the same 11 test tiles, mIoU dropped from 0.841 (2021 imagery)
  to 0.508 (2025 imagery).
  - *Cause:* the 2025 imagery is much darker and bluer, with mean RGB about
    (70, 90, 97) against (113, 111, 90). The model took dark forest for water:
    22% of trees were predicted as water.
  - Matching each image's colours to the training imagery raised it to 0.650
    without retraining.

## 2026-11-12 — Robustness to other imagery (#30, in progress)

- Colour matching of every image to the training imagery, in both training
  and prediction (`match_colours`).
- Stronger augmentation: wider brightness, contrast and colour cast, plus
  saturation, gamma, blur and noise.
- The previous model was kept as `data/models/best_v1.pt`.
- *Problem:* the retraining, started at night, only began in the morning,
  probably because the computer was asleep.
- *Disk space:* freed by purging the pip cache (2.3 GB) and deleting the land
  cover `.ovr` overviews (1.4 GB).
