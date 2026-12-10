"""Join municipal 2020 canopy indices to point locations by quartier."""

import json
from pathlib import Path

from pm25_spatial import _Ring


class NeighborhoodCanopy:
    def __init__(self, features):
        self.labels = []
        self.neighborhoods = []
        for feature in sorted(features, key=lambda row: row["properties"]["id"]):
            properties = feature["properties"]
            label_lon, label_lat = properties["label"]
            self.labels.append({"name": properties["quartier"], "lon": label_lon, "lat": label_lat})
            geometry = feature["geometry"]
            polygons = (geometry["coordinates"] if geometry["type"] == "MultiPolygon"
                        else [geometry["coordinates"]])
            rings = [[_Ring(ring) for ring in polygon] for polygon in polygons]
            actual = properties["canopy_pct"]
            target = properties["canopy_target_pct"]
            values = {"quartier": properties["quartier"], "canopy_pct": actual,
                      "canopy_target_pct": target, "deficit": max(0, (target - actual) / target)}
            self.neighborhoods.append((rings, values))

    def lookup(self, lon, lat):
        for polygons, values in self.neighborhoods:
            if any(exterior.covers(lon, lat) and not any(hole.covers(lon, lat) for hole in holes)
                   for exterior, *holes in polygons):
                return values.copy()
        return None


def load_canopy(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return NeighborhoodCanopy(json.load(stream)["features"])
