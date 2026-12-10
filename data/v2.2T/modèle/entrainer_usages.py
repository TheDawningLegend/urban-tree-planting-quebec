"""Apprendre les usages à partir de la géométrie des parcelles, des bâtiments et des rues."""

import argparse
import csv
import gzip
import io
import json
import math
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import shapefile
from pyproj import CRS, Transformer
from scipy.spatial import cKDTree
from shapely import (
    STRtree, area, bounds, get_coordinates, get_num_coordinates, is_empty, is_valid,
    length, line_interpolate_point, make_valid, point_on_surface, transform,
)
from shapely.geometry import LineString, shape
from sklearn import __version__ as sklearn_version
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold


MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parents[2]
DATA = ROOT / "data" / "pm25"
CLASSES = ("autre", "industriel", "residentiel")
RESIDENTIAL_CODES = {"RF", "RM", "RH", "RC", "RAS"}
SEED = 2026
BLOCK_M = 1500
ROAD_SAMPLE_M = 25


def archive_projection(path):
    with zipfile.ZipFile(path) as archive:
        matches = [name for name in archive.namelist() if name.lower().endswith(".prj")]
        if len(matches) != 1:
            raise ValueError(f"La projection du shapefile {path.name} doit être identifiable.")
        return CRS.from_wkt(archive.read(matches[0]).decode("utf-8-sig"))


def valid_areas(geometries):
    geometries = np.asarray(geometries, dtype=object)
    invalid = ~is_valid(geometries)
    geometries[invalid] = make_valid(geometries[invalid])
    return geometries, ~is_empty(geometries) & (area(geometries) > 0)


def parcel_geometries(path):
    indices, codes, geometries = [], [], []
    with shapefile.Reader(str(path)) as reader:
        for row in reader.iterShapeRecords(fields=["CODE_USAGE"]):
            if row.shape.points:
                geometries.append(shape(row.shape.__geo_interface__))
                codes.append(row.record["CODE_USAGE"])
                indices.append(row.shape.oid)
    geometries, usable = valid_areas(geometries)
    return np.asarray(indices)[usable], np.asarray(codes)[usable], geometries[usable]


def transform_to(geometries, source_crs, target_crs):
    if source_crs.equals(target_crs):
        return geometries
    converter = Transformer.from_crs(source_crs, target_crs, always_xy=True)

    def project(coordinates):
        x, y = converter.transform(coordinates[:, 0], coordinates[:, 1])
        return np.column_stack((x, y))

    return transform(geometries, project)


def features_from_parcels(parcels, locations):
    parcel_area = area(parcels)
    perimeter = length(parcels)
    extents = bounds(parcels)
    width = extents[:, 2] - extents[:, 0]
    height = extents[:, 3] - extents[:, 1]
    nearby = cKDTree(locations)
    return {
        "log_aire_parcelle": np.log1p(parcel_area),
        "log_perimetre_parcelle": np.log1p(perimeter),
        "compacite_parcelle": 4 * math.pi * parcel_area / np.maximum(perimeter ** 2, 1e-12),
        "remplissage_enveloppe": parcel_area / np.maximum(width * height, 1e-12),
        "allongement_parcelle": np.minimum(width, height) / np.maximum(width, height),
        "sommets_par_100_m": get_num_coordinates(parcels) * 100 / np.maximum(perimeter, 1e-12),
        "parcelles_100_m": nearby.query_ball_point(locations, 100, return_length=True) - 1,
        "parcelles_250_m": nearby.query_ball_point(locations, 250, return_length=True) - 1,
    }


def road_geometries(path, crs):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        data = json.load(source)
    lines, major = [], []
    for road in data["features"]:
        roads = road["geometry"]
        coordinates = roads["coordinates"] if roads["type"] == "MultiLineString" else [roads["coordinates"]]
        major_indices = set(road["properties"]["major_segments"])
        for index, line in enumerate(coordinates):
            lines.append(LineString(line))
            major.append(index in major_indices)
    projected = transform_to(np.array(lines, dtype=object), CRS.from_epsg(4326), crs)
    return projected, projected[np.array(major)]


def sample_lines(lines):
    lengths = length(lines)
    counts = np.maximum(1, np.ceil(lengths / ROAD_SAMPLE_M).astype(int))
    fractions = np.concatenate([(np.arange(count) + .5) / count for count in counts])
    points = line_interpolate_point(np.repeat(lines, counts), fractions, normalized=True)
    return get_coordinates(points)


def features_from_roads(path, crs, reference_points, locations):
    roads, major = road_geometries(path, crs)
    output = {}
    for key, group in (("voie", roads), ("artere", major)):
        if not len(group):
            raise ValueError(f"Couche routière sans géométrie de type {key}.")
        matches, distances = STRtree(group).query_nearest(reference_points, all_matches=False, return_distance=True)
        by_point = np.empty(len(locations), dtype=np.float32)
        by_point[matches[0]] = distances
        output[f"log_distance_{key}"] = np.log1p(by_point)
        samples = cKDTree(sample_lines(group))
        for radius in (100, 250):
            output[f"densite_{key}_{radius}_m"] = samples.query_ball_point(locations, radius, return_length=True)
    return output


def building_geometries(path, crs):
    with shapefile.Reader(str(path)) as reader:
        geometries = [shape(item.__geo_interface__) for item in reader.iterShapes() if item.points]
    geometries, usable = valid_areas(geometries)
    return transform_to(geometries[usable], archive_projection(path), crs)


def features_from_buildings(path, crs, parcels, locations):
    buildings = building_geometries(path, crs)
    centers = point_on_surface(buildings)
    built_area = area(buildings)
    parcel_area = area(parcels)
    parcel_ids, building_ids = STRtree(centers).query(parcels, predicate="covers")
    # Une empreinte dont le point intérieur est couvert par plusieurs parcelles revient à la plus petite.
    order = np.lexsort((parcel_ids, parcel_area[parcel_ids], building_ids))
    _, keep = np.unique(building_ids[order], return_index=True)
    parcel_ids, building_ids = parcel_ids[order[keep]], building_ids[order[keep]]
    gross = np.bincount(parcel_ids, built_area[building_ids], minlength=len(parcels))
    biggest = np.zeros(len(parcels))
    np.maximum.at(biggest, parcel_ids, built_area[building_ids])
    nearby = cKDTree(get_coordinates(centers))
    return {
        "batiments_parcelle": np.bincount(parcel_ids, minlength=len(parcels)),
        "log_aire_batie_parcelle": np.log1p(gross),
        "log_aire_batiment_max": np.log1p(biggest),
        "part_batie_parcelle": np.minimum(gross / parcel_area, 1),
        "batiments_100_m": nearby.query_ball_point(locations, 100, return_length=True),
        "batiments_250_m": nearby.query_ball_point(locations, 250, return_length=True),
    }


def label_uses(codes):
    return np.select([np.isin(codes, list(RESIDENTIAL_CODES)), codes == "I", codes == "HY"],
                     ["residentiel", "industriel", "eau"], default="autre")


def spatial_holdout(y, locations):
    blocks = np.floor(locations / BLOCK_M).astype(int)
    _, groups = np.unique(blocks, axis=0, return_inverse=True)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    counts = np.array([(y == label).sum() for label in CLASSES])
    candidates = []
    for train, test in folds.split(locations, y, groups):
        sampled = np.array([(y[test] == label).sum() for label in CLASSES])
        if np.all(sampled > 0) and np.all(sampled < counts):
            candidates.append((float(np.abs(sampled / counts - .2).sum()), train, test))
    if not candidates:
        raise ValueError("Les blocs d’évaluation ne couvrent pas toutes les classes d’usage.")
    _, train, test = min(candidates, key=lambda item: item[0])
    return train, test, int(len(np.unique(groups[train]))), int(len(np.unique(groups[test])))


def make_classifier(y):
    labels, counts = np.unique(y, return_counts=True)
    weights = dict(zip(labels, np.sqrt(len(y) / (len(labels) * counts))))
    return ExtraTreesClassifier(n_estimators=48, max_depth=15, min_samples_leaf=5, max_features="sqrt",
                                class_weight=weights, n_jobs=4, random_state=SEED)


def scores(expected, predicted):
    return {
        "exactitude": accuracy_score(expected, predicted),
        "exactitude_equilibree": balanced_accuracy_score(expected, predicted),
        "f1_macro": f1_score(expected, predicted, labels=CLASSES, average="macro", zero_division=0),
        "par_classe": {label: row for label, row in classification_report(
            expected, predicted, labels=CLASSES, output_dict=True, zero_division=0).items() if label in CLASSES},
        "confusion": confusion_matrix(expected, predicted, labels=CLASSES).tolist(),
    }


def train_and_evaluate(x, contexts, y, feature_names, building_path):
    train, test, train_groups, test_groups = spatial_holdout(y, contexts)
    model = make_classifier(y[train]).fit(x[train], y[train])
    baseline = DummyClassifier(strategy="most_frequent").fit(x[train], y[train])
    metrics = {
        "modele": "Forêt d’arbres extrêmement aléatoires (Extra Trees)",
        "version_sklearn": sklearn_version,
        "classes": list(CLASSES),
        "classe_eau": "Géométrie hydrographique municipale HY conservée, hors classification.",
        "definition_industrie": "Code municipal I. Les sites d’extraction E et les autres usages relèvent de la classe autre.",
        "variables": list(feature_names),
        "n_observations": int(len(y)),
        "n_par_classe": {label: int((y == label).sum()) for label in CLASSES},
        "evaluation": {
            "bloc_m": BLOCK_M, "blocs_entrainement": train_groups, "blocs_test": test_groups,
            "n_entrainement": int(len(train)), "n_test": int(len(test)),
            "modele": scores(y[test], model.predict(x[test])),
            "reference_majoritaire": scores(y[test], baseline.predict(x[test])),
        },
        "importance_variables": dict(sorted(zip(feature_names, model.feature_importances_),
                                            key=lambda entry: -entry[1])),
        "sources": {
            "cibles": "Ville de Québec · Utilisation du sol (codes sans les utiliser comme variables)",
            "voirie": "Ville de Québec · Voies publiques",
            "batiments": "Ville de Québec · Empreintes de bâtiments" if building_path else None,
        },
        "interpretation_score": "Score de vote du modèle pondéré, sans étalonnage probabiliste.",
        "carte": "Prédictions du modèle réentraîné sur toutes les parcelles renseignées après l’évaluation spatiale.",
    }
    print(f"Test spatial : {len(test):,} parcelles, F1 macro {metrics['evaluation']['modele']['f1_macro']:.3f}.", flush=True)
    return make_classifier(y).fit(x, y), metrics


def save_results(options, model, metrics, feature_names, row_ids, predicted, confidence):
    paths = (options.modele, options.mesures, options.predictions)
    if len({path.resolve() for path in paths}) != 3:
        raise ValueError("Le modèle, les mesures et les prédictions doivent avoir des chemins distincts.")
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_DIR) as directory:
        staging = Path(directory)
        binary = staging / "model.joblib"
        audit = staging / "mesures.json"
        predictions = staging / "predictions.csv.gz"
        joblib.dump({"classifier": model, "feature_names": tuple(feature_names)}, binary, compress=3)
        audit.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        with predictions.open("wb") as archive, gzip.GzipFile(fileobj=archive, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as source:
                writer = csv.writer(source)
                writer.writerow(["row_index", "class", "confidence"])
                writer.writerows((index, label, "" if label == "eau" else f"{probability:.4f}")
                                 for index, label, probability in zip(row_ids, predicted, confidence))
        for source, path in zip((binary, audit, predictions), paths):
            source.replace(path)
    print(f"{options.predictions} · {len(row_ids):,} parcelles", flush=True)


def train(options):
    crs = archive_projection(options.usages)
    row_ids, codes, parcels = parcel_geometries(options.usages)
    print(f"{len(parcels):,} parcelles exploitables.", flush=True)
    reference_points = point_on_surface(parcels)
    locations = get_coordinates(reference_points)
    features = features_from_parcels(parcels, locations)
    features.update(features_from_roads(options.voirie, crs, reference_points, locations))
    print("Géométrie parcellaire et routière prête.", flush=True)
    if options.batiments:
        features.update(features_from_buildings(options.batiments, crs, parcels, locations))
        print("Géométrie des bâtiments prête.", flush=True)
    feature_names = tuple(features)
    x = np.column_stack(list(features.values())).astype(np.float32)
    labels = label_uses(codes)
    land = labels != "eau"
    known = land & (codes != "")
    model, metrics = train_and_evaluate(x[known], locations[known], labels[known], feature_names, options.batiments)
    confidence = np.zeros(len(labels), dtype=np.float32)
    predicted = labels.copy()
    probabilities = model.predict_proba(x[land])
    best = np.argmax(probabilities, axis=1)
    predicted[land] = model.classes_[best]
    confidence[land] = probabilities[np.arange(len(best)), best]
    metrics["n_predictions"] = {label: int((predicted == label).sum()) for label in (*CLASSES, "eau")}
    save_results(options, model, metrics, feature_names, row_ids, predicted, confidence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--usages", type=Path, default=DATA / "_usages_source.zip")
    parser.add_argument("--voirie", type=Path, default=MODEL_DIR / "voirie_quebec.geojson.gz")
    buildings = parser.add_mutually_exclusive_group()
    buildings.add_argument("--batiments", type=Path, default=DATA / "_batiments_source.zip")
    buildings.add_argument("--sans-batiments", action="store_const", const=None, dest="batiments")
    parser.add_argument("--modele", type=Path, default=MODEL_DIR / "classifieur_usages.joblib")
    parser.add_argument("--mesures", type=Path, default=MODEL_DIR / "mesures_usages.json")
    parser.add_argument("--predictions", type=Path, default=MODEL_DIR / "predictions_usages.csv.gz")
    options = parser.parse_args()
    try:
        train(options)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
