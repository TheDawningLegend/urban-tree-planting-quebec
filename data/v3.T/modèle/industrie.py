"""Évaluer le contexte d'affectation et exporter les contours d'usage de la V3."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import shapefile
from pyproj import CRS
from shapely import STRtree, area, get_coordinates, intersection, point_on_surface, union_all
from shapely.geometry import shape

MODEL_DIR = Path(__file__).resolve().parent
DATA_DIR = MODEL_DIR.parents[1]
V2_MODEL_DIR = DATA_DIR / "v2.2T" / MODEL_DIR.name
sys.path.insert(0, str(V2_MODEL_DIR))
import entrainer_usages as v2


INPUTS = DATA_DIR / "pm25"
USAGE_URL = "https://www.donneesquebec.ca/recherche/dataset/vque_54"
PLANNING_URL = "https://www.donneesquebec.ca/recherche/dataset/grandes-affectations-du-territoire"
PLANNING_SHP_URL = (
    "https://www.donneesquebec.ca/recherche/dataset/ec849ced-33e2-48b2-870f-892fb303d7a8"
    "/resource/db15b37c-6eda-4a4b-8f91-906d8a2f0a84/download/vdq-schemagrandeaffectation.zip"
)
PLANNING_CODES = {"IC": "Industrie et commerce", "ZP": "Équipement majeur - Zone portuaire"}


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def planning_geometries(path, crs):
    by_code = {code: [] for code in PLANNING_CODES}
    with shapefile.Reader(str(path)) as reader:
        for row in reader.iterShapeRecords(fields=["CODE_AFFEC", "STATUT"]):
            code = row.record["CODE_AFFEC"]
            if code in by_code and row.record["STATUT"] == "En vigueur" and row.shape.points:
                by_code[code].append(shape(row.shape.__geo_interface__))
    source_crs = v2.archive_projection(path)
    output = {}
    for code, items in by_code.items():
        geometries, usable = v2.valid_areas(items)
        if not usable.any():
            raise ValueError(f"Aucune affectation en vigueur pour le code {code}.")
        output[code] = v2.transform_to(geometries[usable], source_crs, crs)
    return output


def features_from_planning(planning, parcels, points):
    features = {}
    for code, region in planning.items():
        spatial_index = STRtree(region)
        containing = spatial_index.query(points, predicate="covered_by")[0]
        inside = np.zeros(len(parcels), dtype=np.float32)
        inside[containing] = 1
        matches, distances = spatial_index.query_nearest(
            points, all_matches=False, return_distance=True
        )
        distance = np.empty(len(parcels), dtype=np.float32)
        distance[matches[0]] = distances
        features[f"point_dans_affectation_{code}"] = inside
        features[f"log_distance_affectation_{code}"] = np.log1p(distance)
        if code == "IC":
            parcel_ids, region_ids = spatial_index.query(parcels, predicate="intersects")
            order = np.argsort(parcel_ids, kind="stable")
            parcel_ids, region_ids = parcel_ids[order], region_ids[order]
            # Les emprises d'affectation peuvent partager des limites ou se chevaucher.
            pieces = intersection(parcels[parcel_ids], region[region_ids])
            boundaries = np.r_[0, np.flatnonzero(np.diff(parcel_ids)) + 1, len(parcel_ids)]
            share = np.zeros(len(parcels), dtype=np.float32)
            if len(parcel_ids):
                ids = parcel_ids[boundaries[:-1]]
                overlapped = [union_all(pieces[start:end]).area
                              for start, end in zip(boundaries[:-1], boundaries[1:])]
                share[ids] = np.minimum(np.asarray(overlapped) / area(parcels[ids]), 1)
            features["part_parcelle_affectation_IC"] = share
    return features


def classify_for_map(classifier, features, labels, codes):
    land = labels != "eau"
    probabilities = classifier.predict_proba(features[land])
    classes = classifier.classes_
    observed_industrial = codes[land] == "I"
    observed_other = (codes[land] != "") & ~observed_industrial
    # Conserver le meilleur choix morphologique compatible avec un usage connu non industriel.
    industrial_column = np.flatnonzero(classes == "industriel").item()
    compatible = probabilities.copy()
    compatible[observed_other, industrial_column] = -1
    winners = np.argmax(compatible, axis=1)
    predictions = labels.copy()
    predictions[land] = np.where(observed_industrial, "industriel", classes[winners])

    scores = np.full(len(labels), np.nan)
    scores[land] = np.where(observed_industrial, np.nan, probabilities[np.arange(len(winners)), winners])
    evidence = np.full(len(labels), "modele", dtype="<U24")
    evidence[codes == "I"] = "utilisation_municipale"
    evidence[~land] = "hydrographie_municipale"
    return predictions, scores, evidence


def evaluate(base, enriched, labels, coordinates, feature_names):
    train, test, train_blocks, test_blocks = v2.spatial_holdout(labels, coordinates)
    reference = v2.make_classifier(labels[train]).fit(base[train], labels[train])
    candidate = v2.make_classifier(labels[train]).fit(enriched[train], labels[train])
    metrics = {
        "bloc_m": v2.BLOCK_M,
        "blocs_entrainement": train_blocks,
        "blocs_test": test_blocks,
        "n_entrainement": len(train),
        "n_test": len(test),
        "reference_v2": v2.scores(labels[test], reference.predict(base[test])),
        "modele_v3": v2.scores(labels[test], candidate.predict(enriched[test])),
        "importance_indice_gini": dict(zip(feature_names, candidate.feature_importances_)),
    }
    for name in ("reference_v2", "modele_v3"):
        scores = metrics[name]["par_classe"]["industriel"]
        print(f"{name} · industriel P={scores['precision']:.3f}, "
              f"R={scores['recall']:.3f}, F1={scores['f1-score']:.3f}", flush=True)
    return metrics


def export_parcel_predictions(destination, row_ids, labels, scores, evidence):
    with destination.open("wb") as archive, gzip.GzipFile(fileobj=archive, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("row_index", "class", "confidence", "land_evidence"))
            writer.writerows((index, label, "" if np.isnan(score) else f"{score:.4f}", source)
                             for index, label, score, source in zip(row_ids, labels, scores, evidence))


def export_official_industry(destination, row_ids, polygons, crs, source_dir):
    import polygones_ml as geography

    wgs84 = CRS.from_epsg(4326)
    boroughs = geography.read_features(source_dir / "_arrondissements_source.geojson")
    boroughs_wgs84 = np.asarray([shape(feature["geometry"]) for feature in boroughs], dtype=object)
    city = union_all([geography.prepare_geometry(item) for item in v2.transform_to(boroughs_wgs84, wgs84, crs)])
    # Garder le numéro de ligne source même lorsqu'une parcelle traverse la limite municipale.
    kept = STRtree([city]).query(polygons, predicate="intersects")[0]
    clipped = intersection(polygons[kept], city)
    polygons_wgs84 = v2.transform_to(clipped, crs, wgs84)
    features = []
    for row_id, geometry in zip(row_ids[kept], polygons_wgs84):
        if geometry.area == 0:
            continue
        geojson = geography.geojson_wgs84(geometry)
        if geojson["coordinates"]:
            features.append({"type": "Feature", "geometry": geojson, "properties": {
                "row_index": int(row_id), "code_usage": "I", "kind": "industriel",
                "land_evidence": "utilisation_municipale",
            }})
    geography.write_gzip(destination, {"type": "FeatureCollection", "features": features, "source": USAGE_URL})
    return len(features)


def train(sources):
    crs = v2.archive_projection(sources.usages)
    row_ids, codes, parcels = v2.parcel_geometries(sources.usages)
    points = point_on_surface(parcels)
    coordinates = get_coordinates(points)
    print(f"{len(parcels):,} parcelles exploitables.", flush=True)
    features = v2.features_from_parcels(parcels, coordinates)
    features.update(v2.features_from_roads(sources.voirie, crs, points, coordinates))
    features.update(v2.features_from_buildings(sources.batiments, crs, parcels, coordinates))
    base = np.column_stack(list(features.values())).astype(np.float32)
    print("Variables V2 calculées. Calcul des affectations.", flush=True)
    planning = planning_geometries(sources.affectations, crs)
    context = features_from_planning(planning, parcels, points)
    enriched = np.column_stack((base, *context.values())).astype(np.float32)
    feature_names = (*features, *context)
    labels = v2.label_uses(codes)
    known = (codes != "") & (labels != "eau")
    evaluation = evaluate(base[known], enriched[known], labels[known], coordinates[known], feature_names)
    model = v2.make_classifier(labels[known]).fit(enriched[known], labels[known])
    predicted, votes, evidence = classify_for_map(model, enriched, labels, codes)
    industrial = labels == "industriel"
    with TemporaryDirectory(dir=MODEL_DIR) as stage:
        staging = Path(stage)
        joblib.dump({"classifier": model, "feature_names": feature_names}, staging / "classifieur_usages_v3.joblib",
                    compress=3)
        export_parcel_predictions(staging / "predictions_usages_v3.csv.gz", row_ids, predicted, votes, evidence)
        official_count = export_official_industry(
            staging / "industrie_observee_quebec.geojson.gz", row_ids[industrial], parcels[industrial], crs,
            sources.sources,
        )
        metrics = {
            "modele": "Extra Trees supervisé, même paramétrage et même découpage spatial qu'en V2",
            "variables": list(feature_names),
            "variables_affectations": list(context),
            "classes": list(v2.CLASSES),
            "evaluation": evaluation,
            "cartographie": {
                "parcelles_exploitables": len(parcels),
                "industrielles_confirmees": int(industrial.sum()),
                "contours_industriels_exportes": official_count,
                "perimetre_contours_exportes": "Ville de Québec, union des arrondissements",
                "industrielles_estimees": int(((predicted == "industriel") & ~industrial).sum()),
                "parcelles_sans_code_usage": int(np.count_nonzero(codes == "")),
                "regle_industrie": "Le code I confirme le contour; l'industrie est prédictible sur les parcelles sans code.",
                "regle_usages_non_industriels": "Résidentiel et autre: meilleur vote compatible avec l'usage industriel connu.",
            },
            "sources": {
                "utilisation_du_sol": {
                    "titre": "Ville de Québec · Utilisation du sol",
                    "url": USAGE_URL, "code_industriel": "I", "licence": "CC BY 4.0",
                    "perimetre_apprentissage": "Polygones d’utilisation du sol fournis dans l’archive, y compris hors ville.",
                    "sha256": file_digest(sources.usages),
                },
                "affectations": {
                    "titre": "Ville de Québec · Grandes affectations du territoire",
                    "url": PLANNING_URL, "telechargement_shp": PLANNING_SHP_URL, "licence": "CC BY 4.0",
                    "octets": sources.affectations.stat().st_size, "sha256": file_digest(sources.affectations),
                    "categories": PLANNING_CODES,
                    "n_polygones_en_vigueur": {code: len(geometries) for code, geometries in planning.items()},
                },
            },
        }
        (staging / "mesures_industrie.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for path in staging.iterdir():
            path.replace(MODEL_DIR / path.name)


def build_large_zones(source_dir):
    import polygones_ml as geography

    with (MODEL_DIR / "mesures_industrie.json").open(encoding="utf-8") as source:
        metrics = json.load(source)
    if file_digest(source_dir / "_usages_source.zip") != metrics["sources"]["utilisation_du_sol"]["sha256"]:
        raise ValueError("Réentraînez le modèle avant de reconstruire les zones avec une autre archive d’usage.")
    cartography = metrics["cartographie"]
    destination = MODEL_DIR / "polygones_usages_v3.geojson.gz"
    with TemporaryDirectory(dir=MODEL_DIR) as directory:
        polygons_path = Path(directory) / destination.name
        geography.prepare_polygons(source_dir, MODEL_DIR / "predictions_usages_v3.csv.gz", polygons_path)
        with gzip.open(polygons_path, "rt", encoding="utf-8") as source:
            layer = json.load(source)
        reference_index = None
        if cartography["industrielles_estimees"] and cartography["contours_industriels_exportes"]:
            with gzip.open(MODEL_DIR / "industrie_observee_quebec.geojson.gz", "rt", encoding="utf-8") as source:
                reference_index = STRtree([shape(item["geometry"]) for item in json.load(source)["features"]])
        for item in layer["features"]:
            properties = item["properties"]
            if properties["kind"] == "industriel":
                if properties["land_confidence"] is None:
                    properties["land_evidence"] = "utilisation_municipale"
                else:
                    properties["land_evidence"] = "modele"
                    if reference_index is not None:
                        outline = shape(item["geometry"])
                        matches = reference_index.query(outline, predicate="intersects")
                        if np.any(area(intersection(outline, reference_index.geometries[matches])) > 0):
                            properties["land_evidence"] = "mixte"
        layer["sources_industrie"] = {"usage_observe": USAGE_URL, "affectations_reglementaires": PLANNING_URL}
        geography.write_gzip(destination, layer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=INPUTS,
                        help="Dossier des archives municipales et de leurs limites géographiques.")
    parser.add_argument("--voirie", type=Path, default=V2_MODEL_DIR / "voirie_quebec.geojson.gz")
    parser.add_argument("--batiments", type=Path)
    parser.add_argument("--affectations", type=Path)
    building_options = parser.add_mutually_exclusive_group()
    building_options.add_argument("--sans-polygones", action="store_true", help="Entraîner et exporter les étiquettes.")
    building_options.add_argument("--polygones-seuls", action="store_true", help="Réutiliser les étiquettes V3 exportées.")
    args = parser.parse_args()
    args.usages = args.sources / "_usages_source.zip"
    args.batiments = args.batiments or args.sources / "_batiments_source.zip"
    args.affectations = args.affectations or args.sources / "_affectations_source.zip"
    try:
        if not args.polygones_seuls:
            train(args)
        if not args.sans_polygones:
            build_large_zones(args.sources)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
