# PM2,5 à Québec · V3

Ouvre la [carte interactive V3](../../figures/carte_pm25_quebec_v3.html) dans un navigateur récent. Les sous-zones sont affichées au départ. Le mode Grandes zones permet de choisir la moyenne ou la médiane des capteurs du secteur. Clique sur une zone, une route ou un capteur pour consulter les données et leur provenance. Le fond rues ou satellite utilise Esri. Sélectionne **Sans fond web** pour consulter les données intégrées sans accès à Internet.

- [Rapport PDF V3](../../figures/rapport_pm25_quebec_v3.pdf)
- [Export GeoJSON compressé](../../figures/donnees_pm25_quebec_v3.geojson.gz)
- [Métriques d’exécution](resultats_v3.json)
- [Préversion V4 et comparaison par sous-zone](../v4.T/README.md)

## Classification industrielle

Le classifieur ExtraTrees reprend les variables V2 de forme, de bâti et de voirie. Le principe supervisé vient de `main`, où le projet apprend à partir d’exemples étiquetés. La V3 utilise les polygones vectoriels de la ville pour suivre les contours à l’échelle des parcelles. La classe commerciale et touristique reste le libellé de la classe complémentaire des autres usages connus. Les surfaces sans classe conservent le libellé Usage indéterminé.

La Ville de Québec publie deux couches qui répondent à des questions différentes.

- **Utilisation du sol** contient l’usage inventorié, avec le code `I` pour les parcelles industrielles. Le fichier d’apprentissage de l’agglomération comporte 460 parcelles industrielles. La carte publie 374 contours inventoriés, découpés aux limites de la ville, et 30 grandes zones industrielles regroupées par quartier. [Jeu de données municipal](https://www.donneesquebec.ca/recherche/dataset/vque_54)
- **Grandes affectations du territoire** indique la vocation prévue dans le schéma d’aménagement de l’agglomération. Les affectations `IC` (Industrie et commerce) et `ZP` (Zone portuaire) ajoutent du contexte pour distinguer des parcelles aux bâtiments semblables. L’archive SHP téléchargée pour la V3 représente **7,77 Mo**. [Jeu de données municipal](https://www.donneesquebec.ca/recherche/dataset/grandes-affectations-du-territoire) · [Archive SHP utilisée](https://www.donneesquebec.ca/recherche/dataset/ec849ced-33e2-48b2-870f-892fb303d7a8/resource/db15b37c-6eda-4a4b-8f91-906d8a2f0a84/download/vdq-schemagrandeaffectation.zip)

Le rapport et les métriques donnent la précision, le rappel et le nombre de parcelles industrielles du test géographique. Le test compare les prédictions V2 et V3 sur la même coupure par blocs de 1,5 km. Pour la carte publiée, le code industriel connu dans l’inventaire municipal a priorité. La couche optionnelle **Contours industriels inventoriés** permet d’afficher cette référence sur la carte. Cette concordance cartographique découle directement de l’utilisation de la source. Le test par blocs mesure séparément la capacité du modèle seul à généraliser. Parmi les capteurs conservés dans l’archive courante, aucun ne fournit de valeur industrielle de référence. [Métriques d’industrie](mod%C3%A8le/mesures_industrie.json)

Le dossier `modèle/` contient le script d’entraînement, le classifieur `.joblib`, les prédictions par parcelle et leurs polygones regroupés par quartier. Sur les parcelles dont le code d’usage connu est différent de `I`, la carte conserve le meilleur vote entre résidentiel et autres usages. L’ExtraTrees peut proposer l’industrie sur une parcelle sans code d’usage.

| Test géographique de l’industrie | V2 | V3 |
| --- | ---: | ---: |
| Parcelles `I` reconnues sur 85 | 41 | 53 |
| Rappel | 48,2 % | 62,4 % |
| Précision | 27,3 % | 26,9 % |
| F1 industriel | 0,349 | 0,376 |

Avec les affectations, le modèle retrouve davantage de parcelles industrielles et produit aussi davantage de faux positifs. Cela motive la priorité donnée aux contours du code `I` sur la carte.

## Estimation des petites routes

Les classes municipales **Locale principale**, **Locale secondaire** et **Locale tertiaire** définissent les routes admissibles. Une composante locale sans mesure peut recevoir une valeur si elle touche une route mesurée et se trouve à 30 m ou moins du polygone d’un quartier disposant de mesures hors route. Pour associer deux routes, le code cherche une extrémité de la voirie à 4 m ou moins de l’autre axe. [Voies publiques](https://www.donneesquebec.ca/recherche/dataset/vque_18) · [Quartiers](https://www.donneesquebec.ca/recherche/dataset/vque_9)

1. Calcule la moyenne des capteurs des routes mesurées qui touchent l’axe, avec un seul vote par capteur.
2. Calcule la moyenne des capteurs hors route dans chaque quartier admissible, puis donne le même poids à chaque quartier disposant de mesures.
3. Donne un poids de **0,5** à la moyenne des routes et de **0,5** à la moyenne des quartiers. Les deux termes sont nécessaires. Seuls les capteurs retenus alimentent les deux groupes.

Avec l’archive courante, cette règle attribue une valeur à **86** composantes sur **4 456** composantes locales admissibles. Par exemple, la 10e Rue reçoit **6,36 µg/m³**, à partir de **6,90 µg/m³** côté routes et **5,82 µg/m³** côté quartier. La carte affiche ces composantes en pointillé et le panneau au clic affiche les deux moyennes. Les six références routières mesurées gardent leur valeur du traitement initial.

## Recalculer la carte

Depuis la racine du dépôt avec Python 3.9 et les dépendances géographiques de la V2.2T (`shapely`, `pyproj`), lance la commande suivante. Les polygones du modèle et les quartiers nécessaires sont déjà inclus. Aucun téléchargement de données supplémentaires n’est requis pour ouvrir la carte ou pour la régénérer avec les agrégats archivés.

```powershell
py -3.9 'data/v3.T/generer_carte_v3.py' --archive 'figures/carte_capteurs.html'
```

Sans `--archive`, le script utilise le RDS quotidien `d6` si disponible, puis les agrégats annuels archivés. `--journees` accepte le CSV quotidien, `--rds` un export quotidien RDS et `--retraiter` appelle le traitement R avec les sources RevolvAir locales. L’HTML intègre un instantané. Après un nouveau traitement, relance le script et recharge le fichier généré. [Prétraitement et qualité des capteurs](../v2.T/README.md)

Les rapports PDF utilisent `matplotlib` et se régénèrent après les cartes avec `py -3.9 'data/v3.T/generer_rapports.py' --version 3`.

### Réentraîner le modèle d’usage du sol

Cette étape sert si les couches d’urbanisme, les variables ou le modèle changent. Le recalcul avec de nouvelles mesures PM2,5 réutilise les polygones livrés. Le script d’entraînement lit `data/pm25/_usages_source.zip`, `_batiments_source.zip`, `_affectations_source.zip`, `_quartiers_source.geojson` et `_arrondissements_source.geojson`. Les sources de la V2 sont indiquées dans son README. L’archive des affectations est liée plus haut. La voirie préparée est livrée dans la V2. [Sources d’apprentissage V2](../v2.2T/README.md)

```powershell
py -3.9 -m pip install -r 'data/v2.2T/requirements-ml.txt'
py -3.9 'data/v3.T/modèle/industrie.py'
```

## Export pour les analyses suivantes

Le GeoJSON contient les couches `limite_municipale`, `grandes_zones`, `sous_zones`, `routes`, `capteurs` et `industrie_observee` dans la propriété `couche`. Les coordonnées sont en WGS84, longitude puis latitude, et `pm25` est en µg/m³ pour 2025. Les identifiants `zone_id`, `subzone_id` et `station_id` servent aux jointures. Les routes 50/50 ont une valeur `pm25`, une méthode et une provenance `road_interpolation`. Leurs champs de moyenne et de médiane de capteurs locaux restent vides. Les PM2,5 manquantes sont en `null`.

Pour associer plus tard les points d’arbres à une zone, utilise une jointure spatiale avec les polygones ou une jointure à la voirie si l’étude porte sur les axes. Garde la provenance et la distance au capteur pour identifier les valeurs extrapolées lors de l’étude des arbres.
