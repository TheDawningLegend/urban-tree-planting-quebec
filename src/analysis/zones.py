"""Group the plantable pixels predicted by the model into zones.

Connected plantable areas are merged, their edges smoothed and the tiny ones
dropped. Each zone gets its surface and the share of each predicted class
inside it: small patches of trees or pavement surrounded by plantable
terrain end up inside a zone, so a zone can be partly covered already.
"""
import numpy as np
from rasterio.features import rasterize, shapes, sieve
from shapely.geometry import shape

from common import CLASS_NAMES

PLANTABLE = CLASS_NAMES.index("plantable")
MIN_ZONE_AREA = 20.0  # m²: smaller zones are dropped, smaller holes filled
SMOOTH = 1.0          # m: radius of the closing then opening of the zone edges


def dilate(mask, radius):
    """Binary dilation of `mask` by a disk of `radius` pixels."""
    padded = np.pad(mask, radius)
    out = np.zeros_like(mask)
    rows, cols = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                out |= padded[radius + dy:radius + dy + rows, radius + dx:radius + dx + cols]
    return out


def erode(mask, radius):
    return ~dilate(~mask, radius)


def plantable_zones(classes, transform, min_area=MIN_ZONE_AREA, smooth=SMOOTH):
    """Zones of plantable terrain in a predicted class map.

    `classes` is a masked array of class values (masked where there is no
    imagery) on the grid `transform`. Returns a list of dicts, largest first:
    'geometry' (shapely polygon in the map CRS), 'area' (m²) and 'shares'
    (share of each class of CLASS_NAMES among the zone's pixels).
    """
    pixel = abs(transform.a)
    plantable = (np.asarray(classes) == PLANTABLE) & ~np.ma.getmaskarray(classes)
    # Closing then opening by a disk, on the pixels (much faster than buffering
    # the polygons): fills narrow gaps and notches, cuts thin links and spurs.
    radius = max(1, round(smooth / pixel))
    plantable = erode(dilate(plantable, radius), radius)
    plantable = dilate(erode(plantable, radius), radius)
    # Drop plantable islands and fill holes smaller than min_area.
    plantable = sieve(plantable.astype(np.uint8), size=max(1, round(min_area / pixel ** 2)))
    # Polygons of the plantable pixels, their staircase edges simplified.
    polygons = (shape(geometry).simplify(pixel) for geometry, _ in
                shapes(plantable, mask=plantable.astype(bool), transform=transform))
    zones = sorted((p for p in polygons if p.is_valid and p.area >= min_area),
                   key=lambda p: -p.area)
    if not zones:
        return []

    # Share of each class in each zone, from the pixels whose centre is inside it.
    ids = rasterize(((z, i + 1) for i, z in enumerate(zones)), out_shape=classes.shape,
                    transform=transform, dtype="int32")
    valid = ~np.ma.getmaskarray(classes) & (ids > 0)
    n = len(CLASS_NAMES)
    counts = np.bincount(ids[valid] * n + np.asarray(classes)[valid],
                         minlength=(len(zones) + 1) * n).reshape(-1, n)[1:]
    shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)
    return [{"geometry": z, "area": z.area, "shares": s} for z, s in zip(zones, shares)]
