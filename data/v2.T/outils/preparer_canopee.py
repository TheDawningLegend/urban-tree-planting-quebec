"""Préparer les limites de quartier et les indices de canopée 2020."""

import argparse
import json
from pathlib import Path

from shapely.geometry import mapping, shape


ROOT = Path(__file__).resolve().parents[3]
INDICES = {
    1:(13,15),2:(39,50),3:(21,25),4:(21,15),5:(42,50),6:(27,25),7:(31,50),
    8:(52,50),9:(22,25),10:(18,25),11:(36,50),12:(19,25),13:(25,25),14:(27,50),
    15:(47,50),16:(22,50),17:(26,25),18:(40,50),19:(40,50),20:(43,50),21:(29,25),
    22:(30,25),23:(17,25),24:(41,50),25:(24,50),26:(25,25),27:(25,25),28:(36,50),
    29:(27,25),30:(15,15),31:(16,15),32:(37,50),33:(37,50),34:(14,25),35:(21,25),
}


def rounded(item):
    if isinstance(item, dict):
        return {key:rounded(value) for key,value in item.items()}
    if isinstance(item, (list,tuple)):
        return [rounded(value) for value in item]
    return round(item, 6) if isinstance(item, float) else item


def prepare(source, output):
    src = json.loads(source.read_text(encoding='utf-8-sig'))
    features = []
    for feature in src['features']:
        properties = feature['properties']
        key = int(properties['ID'])
        geom = shape(feature['geometry']).simplify(0.000018, preserve_topology=True)
        point = geom.representative_point()
        existing, target = INDICES[key]
        features.append({'type': 'Feature', 'geometry': rounded(mapping(geom)), 'properties': {
            'id': key, 'quartier': properties['NOM'], 'canopy_pct': existing, 'canopy_target_pct': target,
            'label': [round(point.x, 6), round(point.y, 6)],
        }})
    if {feature['properties']['id'] for feature in features} != set(INDICES):
        raise ValueError('La liste des quartiers ne correspond pas aux indices de canopée 2020.')
    result = {'type': 'FeatureCollection', 'features': features, 'source': {
        'geometry': 'https://www.donneesquebec.ca/recherche/dataset/vque_9',
        'geometry_license': 'CC BY 4.0',
        'indices': 'https://www.ville.quebec.qc.ca/apropos/planification-orientations/environnement/milieuxnaturels/docs/bilan_vision_arbre_2015_2020.pdf#page=32',
        'indices_year': 2020,
    }}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    print(f'{output} | {len(features)} quartiers')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'data/pm25/_quartiers_source.geojson',
                        help='fichier GeoJSON des quartiers de Québec')
    parser.add_argument('--sortie', type=Path, default=ROOT / 'figures/quebec_canopee_quartiers.geojson',
                        help='couche GeoJSON avec les indices de canopée')
    args = parser.parse_args()
    prepare(args.source, args.sortie)


if __name__ == '__main__':
    main()
