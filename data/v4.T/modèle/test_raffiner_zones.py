"""Régressions sur les distances, les valeurs et la géométrie V4."""

import unittest

from shapely import union_all
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import transform

from polygones_ml import local_projection, wgs84_projection
from raffiner_zones import raffiner_sous_zones


def zone(identifier, geom, value, *, usage="residentiel", quartier="Charlesbourg"):
    return {
        "type": "Feature", "geometry": mapping(transform(wgs84_projection, geom)),
        "properties": {"subzone_id": identifier, "pm25": value, "district_name": quartier,
                       "land_use": usage, "support": "extrapolation_hors_zone"},
    }


def station(identifier, x, y, value, *, usage="residentiel", quartier="Charlesbourg", road=None,
            retained=True):
    position = transform(wgs84_projection, Point(x, y))
    return {"station_id": identifier, "lon": position.x, "lat": position.y, "pm25": value,
            "district_name": quartier, "land_use": usage, "road_id": road, "retained": retained}


def raffiner(zones, stations, **distances):
    return raffiner_sous_zones({"type": "FeatureCollection", "features": zones}, stations, **distances)


class TestRaffinement(unittest.TestCase):
    def test_melange_provenance_et_distance_aux_mesures(self):
        domaine = box(0, 0, 2000, 1000).difference(box(1800, 800, 1900, 900))
        zones = [zone("a", domaine, 10), zone("b", box(2000, 0, 2600, 1000), 20, usage="industriel"),
                 zone("c", box(0, 1000, 1200, 1500), None, usage="industriel")]
        stations = [station("capteur-route", 1900, 200, 8, road="route"),
                    station("hors-traitement", 1900, 950, 333, retained=False),
                    station("lim1", -1000, -1000, 7, quartier="Vieux-Limoilou"),
                    station("lim2", -800, -1000, 7, quartier="Lairet")]
        result, metrics = raffiner(zones, stations)
        self.assertEqual(metrics["distance_protection_m"], 500)
        self.assertAlmostEqual(metrics["max_plus_proche_capteur_limoilou_m"], 200)
        self.assertEqual(metrics["capteurs_conserves"], 3)
        enfants = [f for f in result["features"] if f["properties"]["parent_subzone_id"] == "a"]
        melange, reste = enfants
        self.assertEqual(melange["properties"]["pm25"], 15)
        self.assertEqual(melange["properties"]["pm25_v3"], 10)
        self.assertEqual(melange["properties"]["pm25_voisine"], 20)
        self.assertEqual(melange["properties"]["zone_voisine_id"], "b")
        self.assertEqual(melange["properties"]["voisines_industrielles_sans_pm"], ["c"])
        self.assertEqual(reste["properties"]["pm25"], 10)
        geom_blend, geom_reste = [transform(local_projection, shape(f["geometry"])) for f in enfants]
        self.assertGreaterEqual(geom_blend.distance(Point(1900, 200)), 500)
        self.assertTrue(geom_reste.covers(Point(1900, 200)))
        self.assertLess(geom_blend.intersection(geom_reste).area, 5)
        self.assertLess(union_all([geom_blend, geom_reste]).symmetric_difference(domaine).area, 300)
        self.assertFalse(union_all([geom_blend, geom_reste]).covers(Point(1850, 850)))

    def test_limoilou_et_valeurs_mesurees(self):
        zones = [zone("l", box(0, 0, 1000, 1000), 10, quartier="Maizerets"),
                 zone("n", box(1000, 0, 2000, 1000), 30),
                 zone("m", box(3000, 0, 4000, 1000), 30)]
        stations = [station("lim1", 500, -100, 8, quartier="Vieux-Limoilou"),
                    station("lim2", 500, -701, 8, quartier="Lairet"),
                    station("mesure", 3500, 500, 9)]
        result, metrics = raffiner(zones, stations)
        self.assertEqual(metrics["distance_protection_m"], 700)
        self.assertEqual(result["features"][0]["geometry"], zones[0]["geometry"])
        self.assertEqual(result["features"][0]["properties"]["pm25"], 10)
        mesure = result["features"][-1]["properties"]
        self.assertEqual(mesure["raffinement"], "mesure_conservee")
        self.assertEqual(mesure["pm25"], 9)
        self.assertEqual(mesure["station_id"], "mesure")
        with self.assertRaisesRegex(ValueError, "distance_min_m"):
            raffiner(zones, stations, distance_min_m=600)

    def test_geometrie_limoilou_intacte_avec_plusieurs_capteurs_compatibles(self):
        origine = zone("orig", box(0, 0, 1000, 1000), 6, quartier="Vieux-Limoilou")
        origine["properties"]["station_id"] = "b"
        stations = [station("a", 300, 500, 8, quartier="Vieux-Limoilou"),
                    station("b", 600, 500, 6, quartier="Vieux-Limoilou")]
        result, _ = raffiner([origine], stations)
        self.assertEqual(len(result["features"]), 1)
        self.assertEqual(result["features"][0]["geometry"], origine["geometry"])
        self.assertEqual(result["features"][0]["properties"]["pm25"], 6)

    def test_bordure_locale_distante_et_mesure_intacte(self):
        origine = zone("a", box(0, 0, 2000, 1000), 8)
        origine["properties"].update(support="local", station_id="capteur-local")
        voisine = zone("b", box(2000, 0, 2600, 1000), 20, usage="industriel")
        stations = [station("capteur-local", 100, 500, 8)]
        result, metrics = raffiner([origine, voisine], stations)
        self.assertEqual(metrics["sous_zones_locales_raffinees"], 1)
        enfants = [f for f in result["features"] if f["properties"]["parent_subzone_id"] == "a"]
        melange, mesure = enfants
        self.assertEqual(melange["properties"]["pm25"], 14)
        self.assertEqual(mesure["properties"]["pm25"], 8)
        self.assertEqual(mesure["properties"]["raffinement"], "mesure_conservee")
        for enfant in enfants:
            geometry = transform(local_projection, shape(enfant["geometry"]))
            if enfant is mesure:
                self.assertTrue(geometry.covers(Point(100, 500)))
            else:
                self.assertGreaterEqual(geometry.distance(Point(100, 500)), 500)


if __name__ == "__main__":
    unittest.main()
