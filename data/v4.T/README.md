# V4 — Raffinement des sous-zones de PM2,5

La V4 reprend les sous-zones calculées par la V3 pour la ville de Québec. Elle découpe certaines extrapolations en suivant leurs limites communes avec les sous-zones voisines. Ce traitement géométrique s'appuie sur la classification supervisée de la V3 et conserve les routes dans leur propre couche.

## Calcul des sous-sous-zones

1. Le modèle sélectionne les parties éloignées des sous-zones V3 qui ont une valeur de PM2,5, que cette valeur provienne d'un capteur local ou d'un capteur hors de leur zone. Il exclut les polygones de Vieux-Limoilou, Lairet et Maizerets, ainsi que les surfaces à moins de la distance de protection d'un capteur conservé. Le rayon tient aussi compte des capteurs routiers et des capteurs d'un autre usage afin de protéger leur voisinage. Les valeurs de ces capteurs restent associées à leur usage et à leur couche.
2. Il repère les limites communes avec les sous-zones voisines. Il admet jusqu'à 2,5 m d'écart entre les limites pour tenir compte de la simplification des contours et exige un contact de plus de 5 m sur chaque paire de polygones. Il découpe une bande de la largeur choisie à l'intérieur de la sous-zone d'origine. Si deux bandes se recouvrent, le contact le plus long est prioritaire. Un tri par identifiant garantit un résultat déterministe en cas d'égalité.
3. Une bande reçoit la moyenne de la valeur V3 de sa sous-zone et de la valeur V3 de sa voisine. Chaque valeur compte pour 50 %. Le calcul utilise les valeurs d'origine même lorsque la voisine est elle aussi raffinée. Le reste du polygone conserve sa valeur V3. La géométrie des bandes suit les limites, les obstacles et les distances aux capteurs, ce qui fait varier leur surface selon le secteur. Une sous-zone étroite peut se trouver entièrement dans la bande d'une seule voisine.
4. Un secteur contenant un capteur conservé de même usage prend la mesure exacte de ce capteur. Un capteur d'usage inconnu ou situé sur un polygone d'un autre usage garde sa mesure dans la couche des capteurs et protège lui aussi les surfaces voisines du mélange. Les trois quartiers de Limoilou conservent leurs géométries V3. Si une zone industrielle contiguë a un PM2,5 manquant, le fichier signale son identifiant dans `voisines_industrielles_sans_pm`. Son usage industriel sert à repérer le contexte et une concentration reste nécessaire pour contribuer au calcul.

### Distance de protection

Dans Vieux-Limoilou, Lairet et Maizerets, on calcule pour chaque position distincte de capteur conservé la distance à la position conservée la plus proche. On retient la plus grande de ces distances. Le rayon automatique est le multiple de 100 m strictement supérieur à ce maximum, avec un plancher de 500 m. Ce même rayon sert de largeur de bande par défaut. Lorsque Limoilou a moins de deux positions distinctes, le rayon automatique vaut 500 m et la statistique de voisinage reste absente.

L'export 2025 compte 25 capteurs conservés, dont 20 positions distinctes dans Limoilou. L'espacement calculé vaut 687,725 m, ce qui fixe le rayon de protection et la largeur des bandes à 700 m. Le calcul produit 155 secteurs mélangés dans 109 sous-zones V3, dont 3 à appui local. Il repère aussi 52 sous-zones admissibles qui touchent une zone industrielle sans PM2,5.

Le rayon et la largeur sont des paramètres géométriques. La moyenne V4 permet de tenir compte d'une différence de PM2,5 estimée de part et d'autre d'une limite. Elle ne valide pas un gradient réel et peut manquer des écarts liés au vent, à la circulation ou aux émissions locales. Les données V3, les contributions à la moyenne et les mesures restent consultables individuellement.

## Recalculer la carte et l'export

Depuis la racine du dépôt, après génération de la V3 :

```powershell
py -3.9 "data/v4.T/generer_carte_v4.py"
```

`--entree` sélectionne un autre GeoJSON de la V3. Les options `--distance-min` et `--largeur-bande` fixent en mètres le rayon protégé et la portée des bandes. Chacune doit dépasser l'espacement maximal calculé dans Limoilou. Après retraitement des mesures, régénérer la V3, puis exécuter la commande V4 pour mettre à jour les fichiers.

Le rapport PDF se recalcule à partir des résultats V4 avec la commande suivante.

```powershell
py -3.9 "data/v3.T/generer_rapports.py" --version 4
```

## Fichiers

- [Carte interactive V4](../../figures/carte_pm25_quebec_v4.html). Elle s'ouvre en mode sous-sous-zones. Les modes sous-zones V3 et grandes zones avec moyenne ou médiane permettent de comparer les niveaux d'agrégation. Cliquer sur un polygone ouvre ses valeurs et leur provenance.
- [GeoJSON V4 compressé](../../figures/donnees_pm25_quebec_v4.geojson.gz). Les couches `sous_sous_zones` et `sous_zones` permettent de retrouver les secteurs V4 et les sous-zones V3. Les identifiants `sous_sous_zone_id`, `parent_subzone_id` et `zone_voisine_id`, les valeurs `pm25_v3`, `pm25_voisine`, `pm25`, ainsi que `raffinement` documentent le calcul de chaque secteur. L'export réunit aussi les capteurs, les grandes zones, les routes et la limite municipale pour de futures jointures spatiales.
- [Indicateurs du calcul](resultats_v4.json). Le bilan donne les distances utilisées et les effectifs par type de raffinement.
- [Rapport PDF V4](../../figures/rapport_pm25_quebec_v4.pdf).
