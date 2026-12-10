# PM2,5 à Québec · v2.T

## Actualiser la carte

Depuis la racine du dépôt, lancez cette commande avec Python 3.9 ou plus récent.

```powershell
py -3.9 data/v2.T/generer_carte_pm25.py
```

La commande réécrit `figures/carte_pm25_quebec.html` et `data/pm25/extension_stats.json`. Rechargez ensuite la [carte](../../figures/carte_pm25_quebec.html) dans le navigateur. Le HTML embarque les données calculées au moment de sa génération.

Le générateur lit `data/pm25/pm25.rds` dès que le fichier existe. En son absence, il relit les agrégats de `figures/carte_capteurs.html`. Il affiche la source utilisée dans le terminal et dans la section **Méthode et sources** de la carte.

| Données disponibles | Commande à lancer avec `py -3.9 data/v2.T/generer_carte_pm25.py` |
| --- | --- |
| `data/pm25/pm25.rds` déjà retraité | Commande seule |
| CSV quotidien d6 | Ajouter `--journees chemin/vers/d6.csv` |
| RDS d6 dans un autre dossier | Ajouter `--rds chemin/vers/d6.rds` |
| Export RevolvAir brut 2025 | Ajouter `--retraiter` |
| Agrégats de l’ancienne carte | Ajouter `--archive figures/carte_capteurs.html` |

Pour `--retraiter`, placez `30min_mean_2025.csv` et `stations_with_data.csv` dans `data/raw/revolvair_30min_mean_2025/`. Cette option lance `src/download_traitement_pm25.R` avec R et `data.table`, puis régénère la carte à partir du d6 produit. Le téléchargement de la météo ECCC nécessite Internet si le cache météo est absent. Le générateur cherche Rscript dans le PATH et dans le dossier d’installation standard de R sous Windows. Utilisez `--rscript "C:/chemin/vers/Rscript.exe"` pour un emplacement personnalisé.

## Contrôles appliqués

- **Carte actuelle.** Les moyennes annuelles imputées proviennent de l’ancienne carte. Le générateur reprend ses indicateurs de qualité et de redondance, vérifie les concentrations agrégées et retient les stations situées à Québec.
- **À partir du d6.** Le générateur valide les moyennes journalières, détecte les doublons site-jour et écarte les sites ayant moins de 183 jours valides ainsi que les quatre sites signalés dans le rapport. Il calcule le maximum journalier et signale les jours très élevés sans supprimer ces pointes journalières. Le nettoyage des séries brutes à la demi-heure et l’intégration de la météo sont effectués en amont par le R.

## Fichiers

- `generer_carte_pm25.py` lit les données, applique les contrôles et produit le HTML et les statistiques. Le modèle spatial, la canopée, la voirie et le gabarit HTML sont dans le même dossier.
- `outils/` contient la préparation facultative des couches géographiques et le générateur du [rapport d’audit](../../figures/rapport_pm25_quebec.pdf). Les couches déjà préparées sont livrées dans `figures/`. Le rapport décrit les résultats de l’archive et s’ouvre indépendamment de la carte recalculée.
