# Carte PM2,5 de Québec · V2

Ouvrir la [carte V2](../../figures/carte_pm25_quebec_v2.html) dans un navigateur récent ou consulter le [rapport V2](../../figures/rapport_pm25_quebec_v2.pdf). Le HTML embarque les données et Leaflet. Le fond de rues ou satellite utilise Esri en ligne. La carte reste interactive avec **Sans fond web**.

## Apprentissage des usages du sol

Le pipeline reprend l’idée d’apprendre à partir d’exemples étiquetés. Le U-Net de `main` au commit `7a6b621` apprend la couverture du sol sur des images aériennes pour la plantabilité. La V2 apprend l’usage du sol à l’échelle des polygones municipaux. Ce choix permet d’utiliser des couches vectorielles compactes et d’afficher les classes prédites sur les contours du terrain. L’eau reprend la géométrie hydrographique officielle.

### Construction du classifieur

- **Cibles.** Les codes municipaux définissent les exemples résidentiels ou mixtes, industriels et d’autres usages. Ces codes servent à apprendre et à évaluer le modèle. Les variables utilisées pour prédire proviennent de la géométrie, du bâti et de la voirie.
- **Variables.** Les 20 variables comprennent la surface et la forme du polygone, la surface bâtie, la plus grande empreinte de bâtiment, la proximité des routes et la densité de bâtiments et de voies dans le voisinage. Ces informations permettent, par exemple, de repérer des différences entre un ensemble de petites maisons et une parcelle accueillant un grand bâtiment. La forme seule peut rester ambiguë pour un entrepôt, un commerce ou un équipement public.
- **Extra Trees.** Le classifieur combine les votes de 48 arbres de décision. Il apprend des combinaisons entre les variables et fonctionne sur CPU. La profondeur est limitée à 15 et une feuille doit regrouper au moins 5 exemples pour limiter les règles trop spécifiques. La pondération donne davantage de poids aux classes rares, dont l’industrie, qui compte 460 parcelles parmi les 159 393 exemples étiquetés. Ces réglages définissent un premier modèle léger. [Script d’entraînement](modèle/entrainer_usages.py)

Le modèle pèse 5,1 Mo et fonctionne sur CPU. Le téléchargement supplémentaire de données géographiques a été de 30,46 Mo pour les [empreintes municipales des bâtiments](https://www.donneesquebec.ca/recherche/dataset/empreintes-des-batiments). Les limites de Québec, les quartiers, les usages et la voirie étaient déjà disponibles dans `data/pm25/`.

### Validation et portée

La validation réserve 31 270 parcelles dans des blocs de test de 1,5 km de côté. Conserver les blocs entiers réduit la proximité entre les exemples d’apprentissage et de test. Le F1 macro, qui donne le même poids à chaque classe, est de 0,745 contre 0,308 pour la classe majoritaire. Le modèle livré est ensuite réentraîné sur les 159 393 exemples étiquetés. [Mesures de validation](modèle/mesures_usages.json)

| Classe | Précision | Rappel | Lecture |
| --- | ---: | ---: | --- |
| Résidentiel ou mixte | 98,6 % | 98,5 % | Bonne base pour la carte de Québec sur les blocs testés. |
| Industriel | 27,3 % | 48,2 % | Contours exploratoires avec beaucoup de faux positifs. |
| Autres usages | 90,5 % | 89,8 % | Validation du groupe global, avec plusieurs activités regroupées. |

La précision indique la part des prédictions d’une classe qui correspondent aux étiquettes de référence. Le rappel indique la part des exemples de cette classe que le modèle retrouve. Le score affiché au clic résume les votes du modèle pour l’usage du sol.

La carte affiche **Commercial / touristique** pour la classe `autre`. Ce regroupement comprend aussi des terrains d’autres usages, dont l’extraction. La classe `inconnu`, affichée comme **Usage indéterminé**, identifie les surfaces sans classe attribuée.

## Contours et capteurs

- Les grandes zones regroupent les polygones prédits de même usage par quartier. Leurs contours cartographiques sont simplifiés à 2 m. La carte propose une coloration par **Usage du sol** ou **PM2,5**.
- Le mode **Sous-zones** attribue chaque point au capteur local du même usage le plus proche. Les limites sont à mi-distance. En l’absence de capteur local, la même règle utilise les références du même usage ailleurs dans Québec et signale l’extrapolation.
- Le mode **Grandes zones** affiche la moyenne ou la médiane des seuls capteurs locaux. Les zones sans capteur compatible restent visibles sans concentration. Le contexte des capteurs est vérifié par une référence municipale indépendante des prédictions d’usage.
- Les voies viennent du réseau municipal. Le module routier associe un capteur par nom et proximité, ou par proximité d’une voie classée. Une valeur se prolonge sur l’axe connecté jusqu’à mi-chemin d’un autre capteur de ce même axe, en suivant le tracé. Cette règle conserve la disposition des routes. Avec les données livrées, 6 composantes routières sur 5 279 ont un capteur de référence. [Module routier](modèle/routes.py)

Le clic affiche l’usage, la superficie, le capteur et les données disponibles. L’opacité se règle pour regarder le fond de carte sous les polygones.

La classification de l’usage et l’attribution des PM2,5 ont deux validations distinctes. Sur les sept capteurs résidentiels évaluables, l’erreur absolue moyenne de l’attribution au plus proche est de 1,43 µg/m³, contre 0,95 µg/m³ pour la médiane de référence. Les zones industrielles n’ont actuellement aucun capteur de référence. [Résultats spatiaux](resultats_v2.json)

## Réutiliser les données avec la canopée

Le [GeoJSON compressé](../../figures/donnees_pm25_quebec_v2.geojson.gz) contient les géométries et valeurs de la carte en **WGS84**, longitude puis latitude. `properties.couche` distingue `grandes_zones`, `sous_zones`, `routes`, `capteurs` et `limite_municipale`. Pour les sous-zones, `zone_id` rattache la zone à son parent, `station_id` indique le capteur, `pm25` donne la valeur attribuée en µg/m³ et `support` distingue appui local et extrapolation. Les agrégats `mean` et `median` concernent les capteurs locaux. `null` signale une valeur indisponible. Les métadonnées gardent l’année, la provenance et la validation du modèle d’usage.

```python
import gzip
import json

with gzip.open("figures/donnees_pm25_quebec_v2.geojson.gz", "rt", encoding="utf-8") as fichier:
    donnees = json.load(fichier)
sous_zones = [objet for objet in donnees["features"]
              if objet["properties"]["couche"] == "sous_zones"]
```

Pour la jointure spatiale, `main` renvoie un raster de classes dont la classe `0` regroupe les arbres et les haies. L’export de l’interface produit des figures PNG ou PDF. Le futur pipeline pourra sauvegarder le raster des prédictions en GeoTIFF avec sa transformation affine et son CRS, puis calculer la part de canopée par sous-zone après reprojection dans un CRS métrique commun. Une jointure sur ces agrégats 2025 permet d’étudier une association spatiale. Estimer l’effet d’une plantation demandera des mesures avant et après, des sites témoins et des variables comme la météo et la circulation. [Inférence et export dans `main`](https://github.com/TheDawningLegend/urban-tree-planting-quebec/blob/7a6b6210eedbfe69174bc1c2960fd2d5bbb2f67e/src/main.py#L474-L545)

## Reproduire

Depuis la racine du dépôt, installez les dépendances locales dans l’environnement Python choisi.

```powershell
py -3.9 -m pip install -r data/v2.2T/requirements-ml.txt
```

Les couches préparées et les résultats du modèle sont inclus. La génération met à jour le HTML, les statistiques et le GeoJSON compressé. Après un changement de données PM2,5, relancez la génération puis rechargez le HTML.

```powershell
py -3.9 data/v2.2T/generer_carte_v2.py
py -3.9 data/v2.2T/generer_rapport_v2.py
```

Le générateur détecte `data/pm25/pm25.rds` lorsqu’il existe et utilise sinon les agrégats archivés de `figures/carte_capteurs.html`. Les options `--rds`, `--journees` et `--archive` permettent de choisir une autre entrée. L’option `--retraiter` lance le traitement R lorsque les fichiers RevolvAir bruts sont en place.

Pour réentraîner le classifieur et recréer les géométries, placez les archives sources municipales dans `data/pm25/`. L’empreinte bâtie attendue par défaut est `_batiments_source.zip`. Le script de polygones lit les prédictions par identifiant de ligne de `_usages_source.zip`.

```powershell
py -3.9 data/v2.2T/modèle/entrainer_usages.py
py -3.9 data/v2.2T/modèle/polygones_ml.py
```
