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

## Capteurs dans les grandes zones

Un capteur conservé hors route renseigne le polygone terrestre qui contient son point. La grande zone reprend sa valeur si le capteur est seul et rapporte la moyenne ou la médiane lorsqu’il y en a plusieurs. Chaque sous-zone reprend la valeur du capteur qui lui est attribué selon le partage à mi-distance.

Une zone sans mesure locale qui contient un capteur associé à une voie urbaine peut recevoir une estimation **50 % voie / 50 % zone similaire**. La zone similaire appartient au même usage et dispose de capteurs sur place. Le calcul choisit la zone dont le capteur est le plus proche. Pour un point d’usage indéterminé, la proximité à une voie locale à moins de 8 m déclenche aussi cette règle. Le polygone résidentiel ou commercial voisin peut en bénéficier si sa limite est à 5 m ou moins et se trouve dans le même quartier. La mesure du capteur au point et les deux composantes du mélange sont visibles au clic. Le GeoJSON conserve l’estimation dans `pm25` et sa provenance dans `zone_route_interpolation`. Les champs `mean` et `median` sont réservés aux capteurs sur place.

Le capteur 202 de Val-Bélair illustre cette règle. Son point est dans un contour d’usage indéterminé, à 2,69 m de la zone résidentielle 33 et à 4,77 m de l’axe de la rue de la Méduse. Sa mesure de **9,04 µg/m³** reste consultable sur le marqueur. Le calcul de la voie utilise des références indépendantes du capteur 202. La zone résidentielle 33 reçoit **7,07 µg/m³**, à parts égales entre la rue de la Méduse (**7,56 µg/m³**) et la zone résidentielle 9 (**6,57 µg/m³**). Le capteur le plus proche de cette zone de référence se trouve à 15,64 km du capteur 202.

## Estimation des routes

Le calcul combine à parts égales une moyenne routière et une moyenne de quartiers pour chaque composante sans mesure. Il utilise en priorité les routes mesurées qui touchent la voie, avec une jonction à 4 m ou moins et un seul vote par capteur. Pour les quartiers renseignés dans un rayon de 30 m, il calcule la moyenne des capteurs hors route dans chaque quartier, puis attribue le même poids à chaque quartier. [Voies publiques](https://www.donneesquebec.ca/recherche/dataset/vque_18) · [Quartiers](https://www.donneesquebec.ca/recherche/dataset/vque_9)

Quand une référence voisine manque, le calcul prend l’axe principal mesuré le plus proche, ou une autre route mesurée en l’absence d’axe principal, et le quartier renseigné le plus proche, selon la source manquante. Les estimations routières ne servent jamais de références à d’autres estimations routières. La carte indique si elle a utilisé une référence éloignée et affiche sa distance. Après un changement de données, si un groupe entier de sources manque à Québec, le calcul peut s’appuyer sur l’autre groupe et le signale dans la provenance.

Avec l’archive courante, les **5 279 composantes routières** ont une valeur. Les six références mesurées conservent leur valeur, 118 composantes combinent deux sources voisines et 5 155 font appel à au moins une source plus éloignée. Sur la carte, les routes estimées apparaissent en pointillé. Pour la rue de la Méduse, les deux sources sont éloignées et la valeur constitue une extrapolation.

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

Le GeoJSON contient les couches `limite_municipale`, `grandes_zones`, `sous_zones`, `routes`, `capteurs` et `industrie_observee` dans la propriété `couche`. Les coordonnées sont en WGS84, longitude puis latitude, et `pm25` est en µg/m³ pour 2025. Les identifiants `zone_id`, `subzone_id` et `station_id` servent aux jointures. `local_station_ids` identifie les capteurs directs et `contained_station_ids` les capteurs retenus dans le polygone, y compris ceux associés à une route. Les routes estimées ont une valeur `pm25`, une méthode et une provenance `road_interpolation`. Leurs champs de moyenne et de médiane de capteurs locaux restent vides. Les PM2,5 manquantes sont en `null`.

Pour associer plus tard les points d’arbres à une zone, utilise une jointure spatiale avec les polygones ou une jointure à la voirie si l’étude porte sur les axes. Garde la provenance et la distance au capteur pour identifier les valeurs extrapolées lors de l’étude des arbres.
