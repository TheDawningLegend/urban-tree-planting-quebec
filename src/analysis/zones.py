"""Group the plantable pixels predicted by the model into zones.

Connected plantable areas are merged, their edges smoothed and the tiny ones
dropped. The trees inside a zone's outline or on its edge (up to TREE_REACH
from its plantable terrain) are part of the zone, as are the small patches
of pavement surrounded by plantable terrain, so a zone can be partly covered
already: each zone gets its surface, the share of each predicted class inside
it (the tree share being its canopy cover) and its trees, for drawing.
"""
import numpy as np
from rasterio.features import rasterize, shapes, sieve
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union

from common import CLASS_NAMES

PLANTABLE = CLASS_NAMES.index("plantable")
TREE = CLASS_NAMES.index("tree")
MIN_ZONE_AREA = 20.0  # m²: smaller zones are dropped, smaller holes filled
SMOOTH = 1.0          # m: radius of the closing then opening of the zone edges
TREE_REACH = 10.0     # m: trees up to this far out from a zone are in it (about a crown radius)


def dilate(mask, radius):
    """Dilation of `mask` by a disk of `radius` pixels (for labels, the largest one wins)."""
    padded = np.pad(mask, radius)
    out = np.zeros_like(mask)
    rows, cols = mask.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy <= radius * radius:
                np.maximum(out, padded[radius + dy:radius + dy + rows, radius + dx:radius + dx + cols],
                           out=out)
    return out


def erode(mask, radius):
    return ~dilate(~mask, radius)


def touching(ids):
    """Pairs (a, b) of different non-zero labels of `ids` on neighbouring pixels."""
    pairs = set()
    for first, second in ((ids[:, :-1], ids[:, 1:]), (ids[:-1], ids[1:])):
        found = (first != second) & (first > 0) & (second > 0)
        pairs.update(zip(first[found].tolist(), second[found].tolist()))
    return pairs


def main_pieces(ids, plantable_of, transform):
    """The main piece of each zone of the label raster `ids`, as {label: polygon},
    and a list of the other pieces.

    A zone can come out in pieces (trees across a road from it, or on the far
    side of a building in its hole): its main piece is the one with most of
    its plantable terrain `plantable_of[label]`.
    """
    pieces = {}
    for geometry, i in shapes(ids, mask=ids > 0, transform=transform):
        pieces.setdefault(int(i), []).append(shape(geometry))
    kept = {i: found[0] if len(found) == 1 else
            max(found, key=lambda p: p.intersection(plantable_of[i]).area)
            for i, found in pieces.items()}
    others = [p for i, found in pieces.items() for p in found if p is not kept[i]]
    return kept, others


def plantable_zones(classes, transform, min_area=MIN_ZONE_AREA, smooth=SMOOTH,
                    tree_reach=TREE_REACH):
    """Zones of plantable terrain in a predicted class map, with the trees inside.

    `classes` is a masked array of class values (masked where there is no
    imagery) on the grid `transform`. Returns a list of dicts, largest first:
    'geometry' (shapely polygon in the map CRS), 'area' (m², trees included),
    'shares' (share of each class of CLASS_NAMES among the zone's pixels) and
    'trees' (the zone's tree pixels as a shapely geometry, empty if none).
    """
    pixel = abs(transform.a)
    valid = ~np.ma.getmaskarray(classes)
    values = np.asarray(classes)
    plantable = (values == PLANTABLE) & valid
    # Closing then opening by a disk, on the pixels (much faster than buffering
    # the polygons): fills narrow gaps and notches, cuts thin links and spurs.
    radius = max(1, round(smooth / pixel))
    plantable = erode(dilate(plantable, radius), radius)
    plantable = dilate(erode(plantable, radius), radius)
    # Drop plantable islands and fill holes smaller than min_area.
    min_pixels = max(1, round(min_area / pixel ** 2))
    plantable = sieve(plantable.astype(np.uint8), size=min_pixels)
    # Polygons of the plantable pixels, their staircase edges simplified.
    polygons = (shape(geometry).simplify(pixel) for geometry, _ in
                shapes(plantable, mask=plantable.astype(bool), transform=transform))
    zones = sorted((p for p in polygons if p.is_valid and p.area >= min_area),
                   key=lambda p: -p.area)
    if not zones:
        return []

    # Add the trees: a zone is its plantable pixels plus the tree pixels in its
    # holes or up to tree_reach outside it (the crowns on its edge). Smaller
    # zones are burnt last, so a zone lying in the hole of another keeps its
    # own pixels.
    outline = rasterize(((Polygon(z.exterior), i + 1) for i, z in enumerate(zones)),
                        out_shape=values.shape, transform=transform, dtype="int32")
    # Repeated small dilations: much faster than one by a large disk.
    near = outline
    for _ in range(max(0, round(tree_reach / pixel / 2))):
        near = dilate(near, 2)
    near = np.where(outline > 0, outline, near)
    inside = valid & (((outline > 0) & plantable.astype(bool)) | ((near > 0) & (values == TREE)))
    ids = np.where(inside, near, 0).astype("int32")
    # Fill the holes left smaller than min_area (pavement beside a tree, say).
    ids = sieve(ids, size=min_pixels)
    kept, others = main_pieces(ids, {i + 1: z for i, z in enumerate(zones)}, transform)
    # A piece cut off from its zone but touching another zone's main piece
    # (the far side of a crown shared by two zones) goes to that zone.
    n = len(zones)
    ids = rasterize([(p, i) for i, p in kept.items()]
                    + [(p, n + 1 + k) for k, p in enumerate(others)],
                    out_shape=values.shape, transform=transform, dtype="int32")
    owner = np.zeros(n + len(others) + 1, dtype="int32")
    owner[:n + 1] = np.arange(n + 1)
    for a, b in touching(ids):
        if a <= n < b and owner[b] == 0:
            owner[b] = a
    ids = owner[ids]

    # Merge the zones split by trees (a crown across a lawn strip): those whose
    # main pieces touch and whose plantable terrain is at most tree_reach apart.
    root = np.arange(len(zones) + 1)

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    for a, b in touching(ids):
        if zones[a - 1].distance(zones[b - 1]) <= tree_reach:
            root[find(a)] = find(b)
    root = np.array([find(i) for i in range(len(root))])
    plantable_of = {}
    for i, z in enumerate(zones):
        plantable_of.setdefault(int(root[i + 1]), []).append(z)
    plantable_of = {i: unary_union(found) for i, found in plantable_of.items()}
    kept, _ = main_pieces(root[ids].astype("int32"), plantable_of, transform)
    zones = sorted((p.simplify(pixel) for p in kept.values()), key=lambda p: -p.area)
    zones = [z for z in zones if z.is_valid]

    # Share of each class in each zone, from the pixels whose centre is inside it.
    ids = rasterize(((z, i + 1) for i, z in enumerate(zones)), out_shape=values.shape,
                    transform=transform, dtype="int32")
    inside = valid & (ids > 0)
    n = len(CLASS_NAMES)
    counts = np.bincount(ids[inside] * n + values[inside],
                         minlength=(len(zones) + 1) * n).reshape(-1, n)[1:]
    shares = counts / np.maximum(counts.sum(1, keepdims=True), 1)

    # The trees of each zone, as polygons clipped to it (for drawing).
    trees = {}
    tree_ids = np.where(inside & (values == TREE), ids, 0).astype("int32")
    for geometry, i in shapes(tree_ids, mask=tree_ids > 0, transform=transform):
        trees.setdefault(int(i), []).append(shape(geometry).simplify(pixel))
    trees = [unary_union(trees.get(i + 1, [])).intersection(z) for i, z in enumerate(zones)]
    return [{"geometry": z, "area": z.area, "shares": s, "trees": t}
            for z, s, t in zip(zones, shares, trees)]
