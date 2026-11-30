###################################################################
## Telechargement de la meteo journaliere ECCC 2025              ##
## Version autonome : download_traitement_pm25.R (etape 6) fait ##
## deja ce telechargement et ecrit aussi le .rds                 ##
###################################################################
## Source : Environnement et Changement climatique Canada
##   - horaire : QUEBEC INTL A (stationID 51457) : temperature, rosee,
##     humidite relative, vent, pression (heure normale de l'Est, UTC-5)
##   - precipitations journalieres : QUEBEC/JEAN LESAGE INTL (stationID 26892)
## Sortie : data/meteo/eccc_quebec_jour_2025.csv (jours locaux, America/Toronto)
## Repertoire de travail : la racine du repo urban-tree-planting-quebec
## (acces Internet requis ; le dossier data/meteo/ doit exister)

if (!require("data.table")) install.packages("data.table")
library("data.table")
annee <- 2025

url <- function(station, mois, pas) {
  sprintf(paste0("https://climate.weather.gc.ca/climate_data/bulk_data_e.html?format=csv",
                 "&stationID=%d&Year=%d&Month=%d&Day=1&timeframe=%d&submit=Download+Data"),
          station, annee, mois, pas)
}

## Donnees horaires
h <- rbindlist(lapply(1:12, function(m) fread(url(51457, m, 1), encoding = "UTF-8")))
setnames(h, c("Date/Time (LST)", "Temp (°C)", "Dew Point Temp (°C)", "Rel Hum (%)",
              "Wind Dir (10s deg)", "Wind Spd (km/h)", "Stn Press (kPa)"),
         c("lst", "temp", "rosee", "hr", "dir", "vent", "pression"))
h[, utc := as.POSIXct(lst, tz = "UTC") + 5 * 3600]          # LST = UTC-5
h[, date := as.Date(format(utc, tz = "America/Toronto", "%Y-%m-%d"))]
h <- h[year(date) == annee]
angle <- ifelse(!is.na(h$dir) & h$dir > 0, h$dir * 10 * pi / 180, NA)
h[, `:=`(u = vent * sin(angle), v = vent * cos(angle))]

## Moyennes journalieres
meteo <- h[, .(heures_mesurees = .N,
               temp_moy = mean(temp, na.rm = TRUE), temp_min = min(temp, na.rm = TRUE),
               temp_max = max(temp, na.rm = TRUE), rosee_moy = mean(rosee, na.rm = TRUE),
               hr_moy = mean(hr, na.rm = TRUE), hr_max = max(hr, na.rm = TRUE),
               heures_hr_80 = sum(hr >= 80, na.rm = TRUE),
               vent_moy = mean(vent, na.rm = TRUE), vent_max = max(vent, na.rm = TRUE),
               heures_calme = sum(vent < 5, na.rm = TRUE),
               vent_dir_dominante = round((atan2(sum(u, na.rm = TRUE), sum(v, na.rm = TRUE))
                                           * 180 / pi + 360) %% 360),
               pression_moy = mean(pression, na.rm = TRUE)), by = date]

## Precipitations journalieres
p <- rbindlist(lapply(1:12, function(m) fread(url(26892, m, 2), encoding = "UTF-8")))
p <- p[, .(date = as.Date(`Date/Time`), precip_mm = `Total Precip (mm)`)]
meteo <- merge(meteo, p, by = "date", all.x = TRUE)

## Ecriture
numeriques <- names(meteo)[sapply(meteo, is.double)]
meteo[, (numeriques) := lapply(.SD, round, 2), .SDcols = numeriques]
fwrite(meteo, "data/meteo/eccc_quebec_jour_2025.csv")
nrow(meteo)                                                # 365 jours attendus
