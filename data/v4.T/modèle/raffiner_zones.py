"""Raffiner les bordures des sous-zones de PM2,5 éloignées des mesures."""

from collections import Counter, defaultdict
from math import floor, isfinite
from unicodedata import normalize

from shapely import STRtree, buffer, get_parts, make_valid, union_all
from shapely.geometry import LineString, MultiPolygon, Point, shape
from shapely.ops import transform

from polygones_ml import collection, geojson_geometry, local_projection, polygonal, voronoi_in
from routes import metric_xy


LIMOILOU = {"vieux limoilou", "lairet", "maizerets"}
CONTACT_M = 2.5
LONGUEUR_CONTACT_MIN_M = 2 * CONTACT_M
SEUIL_PLANCHER_M = 500
USAGES_MESURES = {"residentiel", "industriel", "autre"}
ARRONDI_COORDONNEES_M = 0.08


def _normalise_quartier(nom):
    ascii_name = normalize("NFKD", nom or "").encode("ascii", "ignore").decode("ascii")
    return " ".join(ascii_name.lower().replace("-", " ").split())


def _est_limoilou(properties):
    return _normalise_quartier(properties.get("district_name")) in LIMOILOU


def _pm25(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value) and value >= 0:
        return value
    return None


def _capteurs_conserves(stations):
    records = stations["features"] if isinstance(stations, dict) else stations
    result = []
    for record in records:
        properties = record.get("properties", record)
        value = _pm25(properties.get("pm25"))
        if value is None or not properties.get("retained", not properties.get("exclusion")):
            continue
        geometry = record.get("geometry") or {}
        lon, lat = properties.get("lon"), properties.get("lat")
        if (lon is None or lat is None) and geometry.get("type") == "Point":
            lon, lat = geometry["coordinates"][:2]
        if not all(isinstance(coord, (int, float)) and isfinite(coord) for coord in (lon, lat)):
            continue
        xy = metric_xy(lon, lat)
        result.append({**properties, "id": properties.get("station_id"), "xy": xy,
                       "pm25": value, "point": Point(xy)})
    return result


def _seuils(capteurs, distance_min_m, largeur_bande_m):
    points = [Point(xy) for xy in sorted({c["xy"] for c in capteurs if _est_limoilou(c)})]
    # Le maximum évite de baser la protection sur les capteurs d'une même rue très proches.
    plus_grand_ecart = max((min(point.distance(peer) for peer in points if peer is not point)
                           for point in points), default=None) if len(points) >= 2 else None
    reference = plus_grand_ecart or 0
    automatique = max(SEUIL_PLANCHER_M, 100 * (floor(reference / 100) + 1))
    distance = automatique if distance_min_m is None else distance_min_m
    largeur = distance if largeur_bande_m is None else largeur_bande_m
    for valeur, nom in ((distance, "distance_min_m"), (largeur, "largeur_bande_m")):
        if not isinstance(valeur, (int, float)) or not isfinite(valeur) or valeur <= reference:
            raise ValueError(f"{nom} doit être supérieure à {reference:.1f} mètres.")
    return distance, largeur, plus_grand_ecart, len(points)


def _id_zone(properties, index):
    return properties.get("subzone_id") or properties.get("zone_id") or f"zone-{index + 1}"


def _contour(feature):
    geometry = feature.get("geometry")
    return polygonal(make_valid(transform(local_projection, shape(geometry)))) if geometry else MultiPolygon()


def _parties(contour):
    if contour.is_empty:
        return []
    return [contour] if contour.geom_type == "Polygon" else list(contour.geoms)


def _index_contacts(features, contours):
    # Indexer les polygones séparément pour éviter les immenses boîtes englobantes
    # des quartiers constitués de centaines de petits polygones disjoints.
    parties, proprietaires = [], []
    for index, (feature, contour) in enumerate(zip(features, contours)):
        properties = feature["properties"]
        if _pm25(properties.get("pm25")) is None and properties.get("land_use") != "industriel":
            continue
        morceaux = _parties(contour)
        parties.extend(morceaux)
        proprietaires.extend([index] * len(morceaux))
    return STRtree(parties), parties, proprietaires


def _contacts(index, contour, voisinages):
    index_spatial, polygones_voisins, proprietaires = voisinages
    parties = _parties(contour)
    sources, voisines = index_spatial.query(parties, predicate="dwithin", distance=CONTACT_M)
    contacts = defaultdict(list)
    for source, autre in zip(sources, voisines):
        voisin = proprietaires[autre]
        if voisin == index:
            continue
        # Le jeu V3 peut avoir des écarts de quelques mètres après simplification.
        frontiere = parties[source].boundary
        proche = frontiere.intersection(polygones_voisins[autre].boundary.buffer(CONTACT_M, quad_segs=2))
        if proche.length > LONGUEUR_CONTACT_MIN_M:
            contacts[voisin].append(proche)
    for voisin, segments in contacts.items():
        yield voisin, union_all(segments)


def _enregistrer(source, contour, identifier, modifications, *, refait=True):
    properties = {**source["properties"], "pm25_v3": source["properties"].get("pm25"),
                  "pm25_voisine": None, "zone_voisine_id": None, "sous_sous_zone_id": None,
                  "parent_subzone_id": identifier, **modifications}
    result = {**source, "properties": properties}
    if refait:
        result["geometry"] = geojson_geometry(contour)
        properties["area_m2"] = round(contour.area)
    return result


def _enregistrer_fragments(source, identifier, fragments):
    if len(fragments) == 1 and fragments[0][1]["raffinement"] != "melange_voisine":
        contour, changes = fragments[0]
        yield _enregistrer(source, contour, identifier, changes, refait=False)
        return
    for number, (contour, changes) in enumerate(fragments, start=1):
        child_id = f"{identifier}:v4:{number}"
        name = source["properties"].get("subzone_name") or source["properties"].get("zone_name", identifier)
        yield _enregistrer(source, contour, identifier, {
            "subzone_id": child_id, "sous_sous_zone_id": child_id,
            "subzone_name": f"{name} / secteur {number}", **changes,
        })


def _valeurs_mesurees(source, domaine, capteurs, *, decouper):
    properties = source["properties"]
    usage = properties.get("land_use")
    ancrages_v3 = properties.get("local_station_ids")
    if ancrages_v3 is None and usage not in USAGES_MESURES:
        return []
    # Les v3 récentes indiquent déjà les capteurs associés au polygone source.
    ids = (set(ancrages_v3) if ancrages_v3 is not None else
           {capteur["id"] for capteur in capteurs if capteur.get("land_use") == usage})
    anchors = sorted((c for c in capteurs
                      if c["id"] in ids and c.get("road_id") is None
                      and (domaine.contains(c["point"]) or (
                          c["id"] == properties.get("station_id")
                          and domaine.distance(c["point"]) <= ARRONDI_COORDONNEES_M))),
                     key=lambda c: (c["id"] != properties.get("station_id"), str(c["id"])))
    # Les points de même position sont des ex aequo. Utiliser le capteur déjà choisi
    # en V3 si disponible, puis l'identifiant de capteur pour rendre le choix stable.
    uniques = {}
    for c in anchors:
        uniques.setdefault(c["xy"], c)
    if len(uniques) > 1 and not decouper:
        donneur = next(iter(uniques.values()))
        if donneur["id"] != properties.get("station_id"):
            return []
        uniques = {donneur["xy"]: donneur}
    return [(piece, {"pm25": capteur["pm25"], "station_id": capteur["id"],
                     "raffinement": "mesure_conservee"})
            for capteur, piece in voronoi_in(domaine, list(uniques.values()))] if uniques else []


def _bande(contact, largeur):
    # Grouper les tampons de courtes lignes après leur construction. Bufferiser d'un
    # coup les milliers de segments d'une limite fragmentée crée trop d'intersections.
    lignes = []
    for partie in get_parts(contact):
        if partie.geom_type not in {"LineString", "LinearRing"}:
            continue
        points = partie.coords
        lignes.extend(LineString(points[i:i + 65]) for i in range(0, len(points) - 1, 64))
    return union_all(buffer(lignes, largeur, quad_segs=4))


def _raffiner_bordures(index, features, contours, voisinages, protection, largeur, mesure):
    contour = contours[index]
    eligible = polygonal(contour.difference(protection))
    if eligible.is_empty:
        return [(contour, mesure or {"raffinement": "distance_capteur_protegee"})]

    properties = features[index]["properties"]
    valeur = _pm25(properties.get("pm25"))
    candidates = []
    industries_sans_donnees = []
    for voisin, contact in _contacts(index, contour, voisinages):
        props_voisine = features[voisin]["properties"]
        valeur_voisine = _pm25(props_voisine.get("pm25"))
        id_voisine = _id_zone(props_voisine, voisin)
        if valeur_voisine is None and props_voisine.get("land_use") == "industriel":
            industries_sans_donnees.append(id_voisine)
        elif valeur_voisine is not None and valeur_voisine != valeur:
            candidates.append((-contact.length, id_voisine, voisin, contact, valeur_voisine))

    fragments = []
    industries = {"voisines_industrielles_sans_pm": sorted(set(industries_sans_donnees))}
    for _, id_voisine, voisin, contact, valeur_voisine in sorted(candidates, key=lambda c: c[:3]):
        if eligible.is_empty:
            break
        piece = polygonal(eligible.intersection(_bande(contact, largeur)))
        if piece.is_empty:
            continue
        props_voisine = features[voisin]["properties"]
        fragments.append((piece, {
            "raffinement": "melange_voisine", "pm25": (valeur + valeur_voisine) / 2,
            "pm25_voisine": valeur_voisine, "zone_voisine_id": id_voisine,
            "usage_voisine": props_voisine.get("land_use"),
            "station_voisine_id": props_voisine.get("station_id"),
            "poids_pm25_v3": 0.5, "poids_pm25_voisine": 0.5, **industries,
        }))
        eligible = polygonal(eligible.difference(piece))
    if fragments:
        reste = polygonal(contour.difference(union_all([piece for piece, _ in fragments])))
        if not reste.is_empty:
            fragments.append((reste, {**(mesure or {"raffinement": "valeur_v3_conservee"}), **industries}))
        return fragments
    return [(contour, {**(mesure or {"raffinement": "aucune_voisine_mesuree"}), **industries})]


def raffiner_sous_zones(sous_zones_fc, stations, *, distance_min_m=None, largeur_bande_m=None):
    """Produire une collection GeoJSON V4 et ses indicateurs à partir des sous-zones V3."""
    capteurs = _capteurs_conserves(stations)
    distance, largeur, plus_grand_ecart, nombre_limoilou = _seuils(capteurs, distance_min_m, largeur_bande_m)
    # Les arêtes d'un disque polygonal sont légèrement en retrait du rayon nominal.
    protection = union_all([c["point"].buffer(distance / 0.998, quad_segs=32) for c in capteurs])
    features = sous_zones_fc["features"]
    contours = [_contour(feature) for feature in features]
    voisinages = _index_contacts(features, contours)
    bilan = Counter()
    output = []
    for index, (source, contour) in enumerate(zip(features, contours)):
        properties = source["properties"]
        identifier = _id_zone(properties, index)
        limoilou = _est_limoilou(properties)
        if properties.get("support") == "interpolation_zone_route":
            fragments = [(contour, {"raffinement": "melange_route_zone_conserve"})]
        elif limoilou:
            mesures = _valeurs_mesurees(source, contour, capteurs, decouper=False)
            fragments = mesures or [(contour, {"raffinement": "quartier_limoilou_protege"})]
        else:
            mesures = _valeurs_mesurees(source, contour, capteurs, decouper=True)
            if contour.is_empty or _pm25(properties.get("pm25")) is None:
                fragments = mesures or [(contour, {"raffinement": "aucune_estimation_v3"})]
            elif properties.get("support") not in {"local", "extrapolation_hors_zone"}:
                fragments = mesures or [(contour, {"raffinement": "appui_v3_conserve"})]
            elif not capteurs:
                fragments = [(contour, {"raffinement": "aucun_capteur_conserve"})]
            elif len(mesures) > 1:
                # Garder le morceau de chaque capteur quand plusieurs ancrages
                # directs de la V3 se trouvent dans cette sous-zone.
                fragments = mesures
            else:
                mesure = mesures[0][1] if mesures else None
                fragments = _raffiner_bordures(index, features, contours, voisinages, protection, largeur, mesure)
        published = list(_enregistrer_fragments(source, identifier, fragments))
        output.extend(published)
        if any(f["properties"]["raffinement"] == "melange_voisine" for f in published):
            bilan["sous_zones_v3_raffinees"] += 1
            if properties.get("support") == "local":
                bilan["sous_zones_locales_raffinees"] += 1
        if any(f["properties"].get("voisines_industrielles_sans_pm") for f in published):
            bilan["sous_zones_avec_industrie_voisine_sans_pm"] += 1

    counts = Counter(f["properties"]["raffinement"] for f in output)
    return collection(output), {
        "distance_protection_m": distance, "largeur_bande_m": largeur,
        "max_plus_proche_capteur_limoilou_m": round(plus_grand_ecart, 3) if plus_grand_ecart else None,
        "capteurs_limoilou_positions_distinctes": nombre_limoilou,
        "capteurs_conserves": len(capteurs), "sous_zones_v3": len(features),
        "entites_v4": len(output), "secteurs_melanges": counts["melange_voisine"],
        "sous_zones_v3_raffinees": bilan["sous_zones_v3_raffinees"],
        "sous_zones_locales_raffinees": bilan["sous_zones_locales_raffinees"],
        "sous_zones_avec_industrie_voisine_sans_pm": bilan["sous_zones_avec_industrie_voisine_sans_pm"],
        "entites_par_raffinement": dict(sorted(counts.items())),
    }
