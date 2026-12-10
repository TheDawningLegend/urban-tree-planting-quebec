"""Préparer les limites municipales, la voirie et le masque résidentiel."""

import argparse
import base64
import gzip
import json
import math
import warnings
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapefile
from pyproj import CRS, Transformer
from shapely import STRtree, make_valid, points, union_all
from shapely.geometry import LineString, mapping, shape
from shapely.ops import transform


ROOT = Path(__file__).resolve().parents[3]
ORIGIN = (-71.245, 46.825)
Y_METRES = 111195.08
X_METRES = Y_METRES * math.cos(math.radians(ORIGIN[1]))
STEP = 10
RESIDENTIAL = {'RF', 'RM', 'RH', 'RC', 'RAS'}
MAJOR = {'Artère principale', 'Artère secondaire', 'Collecteur principal', 'Collecteur secondaire', 'Autoroute'}
SOURCES = {
    'limites': {'name':'Ville de Québec · Arrondissements', 'url':'https://www.donneesquebec.ca/recherche/dataset/5ddf584d-b73d-4cd7-b203-28c3b5364d66', 'license':'CC BY 4.0'},
    'voirie': {'name':'Ville de Québec · Voies publiques', 'url':'https://www.donneesquebec.ca/recherche/dataset/vque_18', 'license':'CC BY 4.0'},
    'residentiel': {'name':'Ville de Québec · Utilisation du sol (RF, RM, RH, RC, RAS)', 'url':'https://www.donneesquebec.ca/recherche/dataset/vque_54', 'license':'CC BY 4.0'},
    'quartiers': {'name':'Ville de Québec · Quartiers', 'url':'https://www.donneesquebec.ca/recherche/dataset/vque_9', 'license':'CC BY 4.0'},
    'canopee': {'name':'Ville de Québec · Bilan Vision de l’arbre, pages 32–34', 'url':'https://www.ville.quebec.qc.ca/apropos/planification-orientations/environnement/milieuxnaturels/docs/bilan_vision_arbre_2015_2020.pdf#page=32'},
}


def xy(lon, lat):
    return ((np.asarray(lon)-ORIGIN[0])*X_METRES, (np.asarray(lat)-ORIGIN[1])*Y_METRES)


def lnglat(x, y):
    return (np.asarray(x)/X_METRES+ORIGIN[0], np.asarray(y)/Y_METRES+ORIGIN[1])


def coords_rounded(item):
    if isinstance(item, dict):
        return {key:coords_rounded(value) for key,value in item.items()}
    if isinstance(item, (list,tuple)):
        return [coords_rounded(value) for value in item]
    return round(item, 6) if isinstance(item, float) else item


def features_in(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))['features']


def prepare(source_dir, output):
    boroughs = features_in(source_dir / '_arrondissements_source.geojson')
    city = union_all([make_valid(shape(feature['geometry'])) for feature in boroughs])
    west, south, east, north = city.bounds
    x_min, y_min = xy(west, south)
    x_max, y_max = xy(east, north)
    x0, y0 = math.floor(x_min/STEP), math.floor(y_min/STEP)
    x1, y1 = math.ceil(x_max/STEP), math.ceil(y_max/STEP)
    print('Limites', city.geom_type, (x0, y0, x1, y1), flush=True)

    municipal = transform(xy, city)
    lines = defaultdict(list)
    major_lines = defaultdict(list)
    road_meta = {}
    for feature in features_in(source_dir / '_voies_source.geojson'):
        details = feature['properties']
        name = details.get('NOM_TOPOGRAPHIE')
        if not name or details.get('TYPE') != 'Tronçon' or name.startswith(('Bretelle', 'Rampe')):
            continue
        if details.get('GENERIQUE') in {'Sentier', 'Piste cyclable'}:
            continue
        line = transform(xy, shape(feature['geometry']))
        if not municipal.covers(line):
            line = municipal.intersection(line)
        for part in line.geoms if hasattr(line, 'geoms') else (line,):
            if not isinstance(part, LineString) or part.is_empty:
                continue
            coordinates = coords_rounded(mapping(transform(lnglat, part.simplify(1.0)))['coordinates'])
            lines[name].append(coordinates)
            if details.get('CLASSIFICATION_ROUTIERE') in MAJOR:
                major_lines[name].append(len(lines[name])-1)
            road_meta.setdefault(name, set()).add(details.get('CLASSIFICATION_ROUTIERE') or '')
    print('Routes', len(lines), len(major_lines), flush=True)

    usage_path = source_dir / '_usages_source.zip'
    with zipfile.ZipFile(usage_path) as archive:
        crs = CRS.from_wkt(archive.read('vdq-utilisationdusol.prj').decode('ascii'))
    proj = Transformer.from_crs(crs, 4326, always_xy=True)
    print('Projection', proj.source_crs.name, flush=True)

    def convert(source_x, source_y):
        return xy(*proj.transform(source_x, source_y))

    residential = []
    with shapefile.Reader(str(usage_path)) as reader, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for row in reader.iterShapeRecords(fields=['CODE_USAGE']):
            if row.record['CODE_USAGE'] in RESIDENTIAL and row.shape.points:
                parcel = transform(convert, shape(row.shape.__geo_interface__))
                if not parcel.is_empty:
                    residential.append(parcel)
    print('Parcelles', len(residential), flush=True)
    tree = STRtree(residential)
    mask = np.zeros((y1-y0, x1-x0), dtype=np.uint8)
    for first in range(y0, y1, 48):
        last = min(first+48, y1)
        x, y = np.meshgrid((np.arange(x0, x1)+0.5)*STEP, (np.arange(first, last)+0.5)*STEP)
        hits = tree.query(points(x.flatten(), y.flatten()), predicate='intersects')[0]
        mask[first-y0:last-y0, :].flat[hits] = 1
    print('Pixels résidentiels', int(mask.sum()), flush=True)
    compressed = zlib.compress(np.packbits(mask, axis=None).tobytes(), 9)

    features = [{
        'type': 'Feature', 'properties': {'layer': 'boundary'},
        'geometry': coords_rounded(mapping(city)),
    }]
    for i, (name, segments) in enumerate(sorted(lines.items())):
        features.append({
            'type': 'Feature',
            'properties': {'layer': 'road', 'road_id': i, 'road_name': name,
                           'major_segments': major_lines.get(name, []), 'classes': sorted(road_meta[name])},
            'geometry': {'type': 'MultiLineString', 'coordinates': segments},
        })
    document = {
        'type': 'FeatureCollection', 'features': features, 'sources': SOURCES,
        'residential_mask': {'x0': x0, 'y0': y0, 'width': x1-x0, 'height': y1-y0, 'step_m': STEP,
                             'lon0': ORIGIN[0], 'lat0': ORIGIN[1], 'x_metres': X_METRES, 'y_metres': Y_METRES,
                             'packed': base64.b64encode(compressed).decode('ascii')},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, ensure_ascii=False, separators=(',', ':')).encode()
    output.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0))
    print(output, output.stat().st_size, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=ROOT / 'data/pm25',
                        help='dossier des fichiers _arrondissements_source.geojson, _voies_source.geojson et _usages_source.zip')
    parser.add_argument('--sortie', type=Path, default=ROOT / 'figures/quebec_spatial.geojson.gz',
                        help='couche GeoJSON compressée à écrire')
    args = parser.parse_args()
    prepare(args.sources, args.sortie)


if __name__ == '__main__':
    main()
