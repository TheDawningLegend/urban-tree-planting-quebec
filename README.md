# urban-tree-planting-quebec
Machine learning pipeline to identify and prioritize tree planting sites in Quebec City using aerial imagery and open geospatial data.

## PM2.5 data (RevolvAir)

The PM2.5 analysis (`src/download_traitement_pm25.R`, then `src/modele_pm25.R`) uses the RevolvAir.org 2025 export of 30-minute means. These files are not versioned (`data/**` is in `.gitignore`).

1. Get the `revolvair_30min_mean_2025` export from [RevolvAir.org](https://revolvair.org). It contains `30min_mean_2025.csv` and `stations_with_data.csv`.
2. Put the folder in `data/raw/revolvair_30min_mean_2025/`.
3. Run the R scripts from the repository root. Daily ECCC weather is downloaded automatically into `data/meteo/` (CSV + RDS), and the final dataset is written to `data/pm25/pm25.rds`.

Data supplied by [RevolvAir.org](https://revolvair.org) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en). Source: RevolvAir 2025 export, 30-minute means. Changes: quality control, outlier removal, daily means, grouping of nearby sensors and a merge with ECCC weather (see `src/download_traitement_pm25.R`). Weather data: Environment and Climate Change Canada.

## Carte PM2,5 · v2.T

Le [dossier v2.T](data/v2.T/README.md) décrit les contrôles appliqués et la commande pour régénérer la carte après le traitement des données.
