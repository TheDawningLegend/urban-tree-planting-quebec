# Carte PM2,5 de Québec · V2

Ouvrir la [carte V2](../../figures/carte_pm25_quebec_v2.html) dans un navigateur récent ou consulter le [rapport V2](../../figures/rapport_pm25_quebec_v2.pdf). Le HTML embarque les données et Leaflet. Le fond de rues ou satellite utilise Esri en ligne. La carte reste interactive avec **Sans fond web**.

## Apprentissage des usages du sol

Le pipeline reprend l’idée de classification supervisée du U-Net de `main` au commit `7a6b621`. Le U-Net classe l’imagerie pour la plantabilité. Le classifieur V2 **Extra Trees** apprend sur des polygones municipaux étiquetés et prédit leur usage résidentiel, industriel ou autre. Il reçoit 20 variables de forme, d’empreinte bâtie et de voirie. Les codes municipaux d’usage servent de cibles. L’eau reprend la géométrie hydrographique officielle.

Le modèle pèse 5,1 Mo et fonctionne sur CPU. Le téléchargement supplémentaire de données géographiques a été de 30,46 Mo pour les [empreintes municipales des bâtiments](https://www.donneesquebec.ca/recherche/dataset/empreintes-des-batiments). Les limites de Québec, les quartiers, les usages et la voirie étaient déjà disponibles dans `data/pm25/`.

La [validation géographique](modèle/mesures_usages.json) donne un F1 macro de 0,745 contre 0,308 pour la classe majoritaire. Les chiffres industriels sont plus modestes, avec 27 % de précision et 48 % de rappel. Les contours industriels servent à l’exploration. Le score de vote affiché au clic décrit la classification d’usage.

## Contours et capteurs

- Les grandes zones regroupent les polygones prédits de même usage par quartier. Leurs contours cartographiques sont simplifiés à 2 m. La carte propose une coloration par **Usage du sol** ou **PM2,5**.
- Le mode **Sous-zones** attribue chaque point au capteur local du même usage le plus proche. Les limites sont à mi-distance. En l’absence de capteur local, la même règle utilise les références du même usage ailleurs dans Québec et signale l’extrapolation.
- Le mode **Grandes zones** affiche la moyenne ou la médiane des seuls capteurs locaux. Les zones sans capteur compatible restent visibles sans concentration. Le contexte des capteurs est vérifié par une référence municipale indépendante des prédictions d’usage.
- Les voies ont leurs propres géométries. Une valeur se prolonge sur l’axe connecté jusqu’à mi-chemin d’un autre capteur de ce même axe, en suivant le tracé. Les axes sans capteur gardent un tracé neutre.

Le clic affiche l’usage, la superficie, le capteur et les données disponibles. L’opacité se règle pour regarder le fond de carte sous les polygones.

## Reproduire

Depuis la racine du dépôt, installez les dépendances locales dans l’environnement Python choisi.

```powershell
py -3.9 -m pip install -r data/v2.2T/requirements-ml.txt
```

Les couches préparées et les résultats du modèle sont inclus. Après un changement de données PM2,5, relancez la génération puis rechargez le HTML.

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
