# PM2,5 à Québec · V5

La carte affiche par défaut une surface continue calculée à partir des valeurs des sous-sous-zones V4. Clique sur le dégradé pour lire le PM2,5 à la longitude et à la latitude sélectionnées. Les routes gardent leurs tracés et leurs valeurs V4. Les contours et valeurs des zones V4 restent consultables avec les commandes de la carte.

- [Carte interactive V5](../../figures/carte_pm25_quebec_v5.html)
- [Surface V5 en JSON compressé](../../figures/surface_pm25_quebec_v5.json.gz)
- [Paramètres et bilan de génération](resultats_v5.json)
- [GeoJSON de référence V4](../../figures/donnees_pm25_quebec_v4.geojson.gz)
- [Méthodologie future pour l’interprétation des arbres](../interpretation/README.md)

## Calcul de la surface et affichage

1. Prendre la valeur de PM2,5 de la sous-sous-zone V4 à chaque nœud d’une grille de calcul de 50 m. Pour les nœuds sans valeur V4, prendre la valeur du nœud renseigné le plus proche. Conserver la distance à cet appui pour repérer les extrapolations.
2. Appliquer un noyau gaussien d’écart-type de 225 m. Les valeurs des sous-zones voisines influencent progressivement la surface à travers leurs limites. Entre les nœuds, l’interpolation bilinéaire donne une valeur à chaque coordonnée. La grille de calcul sert à produire le dégradé.
3. Dans un rayon de 100 m d’un capteur retenu, attribuer exactement la valeur du capteur. La correction rejoint progressivement la surface lissée entre 100 et 200 m du point. Si deux disques se recouvrent, le capteur le plus proche est choisi. À égalité, l’ordre des identifiants départage les deux. Avec des mesures différentes, le changement de capteur dans la partie commune peut produire un saut.
4. Afficher la surface à l’intérieur de la limite municipale. Afficher séparément les routes, les capteurs et, à la demande, les polygones V4. Les données intégrées restent consultables lorsque le fond de carte web est indisponible.

La V5 utilise une méthode d’interpolation géographique déterministe. Elle comble aussi les secteurs où la V4 avait un PM2,5 manquant, parfois à grande distance des données. La distance d’appui se rapporte à une cellule V4 renseignée. Cette dernière peut elle-même être extrapolée. L’échelle de 225 m règle l’aspect du dégradé et la distance de 100 m protège la valeur du capteur. Ce sont des paramètres de cartographie et aucune mesure supplémentaire n’est créée par le lissage.

Pour l’édition actuelle, **26 240 des 186 671 nœuds municipaux** reçoivent un prolongement avant lissage. La plus grande distance à un nœud V4 renseigné vaut **922 m**. Les 25 mesures retenues sont vérifiées à leurs coordonnées. Les capteurs 456 et 543 sont à environ 62 m l’un de l’autre et leurs disques se chevauchent.

## Régénérer et interroger la surface

Exécuter depuis la racine du dépôt avec Python 3.9 et les dépendances géographiques. La commande peut réutiliser les fichiers V3 et V4 du dépôt pour lire les couches et rendre la carte.

```powershell
py -3.9 -m pip install -r 'data/v2.2T/requirements-ml.txt'
py -3.9 'data/v5.T/generer_carte_v5.py'
py -3.9 'data/v5.T/generer_carte_v5.py' --point -71.4537627605 46.8701249778
```

`--entree` sélectionne le GeoJSON V4. `--pas`, `--sigma` et `--transition` règlent en mètres le pas de grille, la portée du lissage et la largeur de la transition après le disque de 100 m. Le JSON regroupe les paramètres, la grille, la limite et les stations retenues. `--point` renvoie le PM2,5 en µg/m³ ou `null` si le point est hors de la ville. La fonction `sample_surface(surface, lon, lat)` du module `modèle/surface_pm25.py` utilise le même format pour les jointures futures.

Dans l’export, `surface.grid.values` contient la surface de base avant correction des capteurs. Les listes `values`, `mask` et `source_distance_m` sont stockées par lignes d’ouest en est, en partant de la ligne sud. Le premier nœud se situe à `xmin_m`, `ymin_m` dans le repère décrit par `surface.projection`. La fonction de lecture applique l’interpolation puis la correction analytique des capteurs à la coordonnée demandée.

Après un retraitement des mesures, régénérer dans l’ordre V3, V4, puis V5. Chaque carte HTML affiche les données de sa dernière génération.
