"""Contrôler les raccords, les valeurs manquantes et les ancrages de la V5."""

import unittest

from shapely.geometry import Point, box, mapping
from shapely.ops import transform

from polygones_ml import wgs84_projection
from surface_pm25 import build_surface, sample_surface


def feature(layer, geometry, name, **properties):
    return {"type": "Feature", "id": name, "properties": {"couche": layer, **properties},
            "geometry": mapping(transform(wgs84_projection, geometry))}


def lon_lat(x, y):
    return transform(wgs84_projection, Point(x, y)).coords[0]


def sample_export(stations=()):
    return {"type": "FeatureCollection", "features": [
        feature("limite_municipale", box(0, 0, 1000, 800), "quebec"),
        feature("sous_sous_zones", box(0, 0, 500, 600), "west", pm25=0),
        feature("sous_sous_zones", box(500, 0, 1000, 600), "east", pm25=10),
        feature("sous_sous_zones", box(0, 600, 1000, 800), "missing", pm25=None),
        *stations,
    ]}


class SurfaceTests(unittest.TestCase):
    def test_gradient_and_municipal_limit(self):
        surface, stats = build_surface(sample_export(), sigma_m=100)
        at = lambda x, y: sample_surface(surface, *lon_lat(x, y))

        self.assertGreater(stats["completed_nodes"], 0)
        self.assertEqual(stats["source_polygons"], 2)
        self.assertLess(at(110, 400), at(475, 400))
        self.assertLess(at(475, 400), at(525, 400))
        self.assertGreater(at(920, 735), 9)
        self.assertIsNotNone(at(1, 400))
        self.assertIsNone(at(-1, 400))

    def test_seed_value_until_100_m_and_transition(self):
        retained = feature("capteurs", Point(400, 400), "capteur-1", station_id=1, retained=True, pm25=12)
        excluded = feature("capteurs", Point(620, 400), "capteur-2", station_id=2, retained=False, pm25=30)
        source, _ = build_surface(sample_export((retained, excluded)), sigma_m=100)
        no_station, _ = build_surface(sample_export(), sigma_m=100)
        at = lambda x: sample_surface(source, *lon_lat(x, 400))

        self.assertEqual(at(400), 12)
        self.assertEqual(at(500), 12)
        self.assertAlmostEqual(at(500.01), 12, places=5)
        self.assertLess(at(550), 12)
        self.assertAlmostEqual(at(600), sample_surface(no_station, *lon_lat(600, 400)), places=5)
        self.assertLess(at(620), 12)

    def test_nearest_and_coincident_stations(self):
        stations = (
            feature("capteurs", Point(470, 400), "capteur-2", station_id=2, pm25=11),
            feature("capteurs", Point(470, 400), "capteur-1", station_id=1, pm25=3),
            feature("capteurs", Point(560, 400), "capteur-3", station_id=3, pm25=7),
        )
        surface, stats = build_surface(sample_export(stations))
        self.assertEqual(stats["overlapping_station_pairs"], 3)
        self.assertEqual(stats["coincident_station_pairs"], 1)
        self.assertEqual(sample_surface(surface, *lon_lat(470, 400)), 3)
        self.assertEqual(sample_surface(surface, *lon_lat(550, 400)), 7)


if __name__ == "__main__":
    unittest.main()
