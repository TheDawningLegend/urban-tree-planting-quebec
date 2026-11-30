###################################################################
## Pipeline de traitement des donnees PM2.5 RevolvAir 2025       ##
## Chaque etape produit un jeu de donnees : d1, d2, d3, d4, ...  ##
###################################################################

## Repertoire de travail : la racine du repo urban-tree-planting-quebec
## setwd("~/urban-tree-planting-quebec")
## Entrees : donnees RevolvAir dans data/raw/revolvair_30min_mean_2025/
##   (non versionnees : voir le README pour les obtenir)
## Sorties : data/meteo/ (meteo ECCC, CSV + RDS) et data/pm25/pm25.rds (d6)

if (!require("data.table")) install.packages("data.table")
library("data.table")

dossier.donnees <- "data/raw/revolvair_30min_mean_2025"


#############################################
## Etape 1 : chargement des donnees (d1)   ##
#############################################

## Colonnes gardees : identite, temps, PM2.5 (fusionne, canal A, canal B)
## et controle de qualite. La meteo des capteurs est laissee de cote
## (on prendra celle d'ECCC).
colonnes <- c("station_id", "period_start", "sample_count",
              "pm25_mean", "pm25_n", "pm25_atm_mean", "pm25_atm_b_mean",
              "qc_pm25_invalid_count")
d1 <- fread(file.path(dossier.donnees, "30min_mean_2025.csv"), select = colonnes)

## Le capteur 414 remplace le 160 au meme endroit (85 m) : un seul identifiant
d1[station_id == 414, station_id := 160]

## Informations sur les stations : nom, type d'instrument, position
stations <- fread(file.path(dossier.donnees, "stations_with_data.csv"), encoding = "UTF-8")
stations[, type_instrument := ifelse(source_id %in% c(1, 9), "citoyen",
                              ifelse(source_id == 10, "experimental", "officiel"))]
d1 <- merge(d1, stations[, .(station_id = id, nom = name, type_instrument, lat, long)],
            by = "station_id")

## Stations horaires (officielles) : une seule mesure par fenetre
d1[, horaire := median(sample_count) < 6, by = station_id]

## Temps : period_start est en UTC ; on ajoute l'heure de Quebec
d1[, period_start := as.POSIXct(period_start, tz = "UTC")]
d1[, heure_locale := .POSIXct(as.numeric(period_start), tz = "America/Toronto")]
setorder(d1, station_id, period_start)

## Verifications
nrow(d1)                                                   # nombre de lignes
table(unique(d1[, .(station_id, type_instrument)])$type_instrument)
sum(duplicated(d1[, .(station_id, period_start)]))         # doublons station x instant
summary(d1$pm25_mean)


######################################################
## Etape 2 : valeurs aberrantes aux 30 min (d2)     ##
######################################################

## Une valeur douteuse est mise a NA (la ligne est gardee) et la colonne
## retrait indique pourquoi. Chaque regle ne touche que les valeurs encore valides.
d2 <- copy(d1)
d2[, retrait := NA_character_]

## 2a. Hors bornes physiques
d2[!is.na(pm25_mean) & (pm25_mean < 0 | pm25_mean > 500),
   `:=`(retrait = "hors_bornes", pm25_mean = NA)]

## 2b. Rejetee par le controle de qualite de RevolvAir
d2[!is.na(pm25_mean) & qc_pm25_invalid_count > 0,
   `:=`(retrait = "qc_revolvair", pm25_mean = NA)]

## 2c. Moins de 3 mesures dans la fenetre (capteurs a 30 min seulement)
d2[!is.na(pm25_mean) & !horaire & pm25_n < 3,
   `:=`(retrait = "peu_de_mesures", pm25_mean = NA)]

## 2d. Desaccord entre les canaux A et B (EPA, QAPP AASB-QAPP-004, tableau A6-3) :
##     ecart > 5 ug/m3 et > 35 % de la moyenne des deux canaux
d2[, ecart.AB := abs(pm25_atm_mean - pm25_atm_b_mean)]
d2[!is.na(pm25_mean) & !is.na(ecart.AB) & ecart.AB > 5 &
     ecart.AB > 0.35 * (pm25_atm_mean + pm25_atm_b_mean) / 2,
   `:=`(retrait = "desaccord_AB", pm25_mean = NA)]

## 2e. Pic isole : > mediane du reseau + 35 ug/m3 et > 4 fois cette mediane,
##     pendant au plus une heure (2 creneaux consecutifs)
d2[, reseau := median(pm25_mean, na.rm = TRUE), by = period_start]
d2[, haut := !is.na(pm25_mean) & pm25_mean > reseau + 35 & pm25_mean > 4 * pmax(reseau, 1)]
d2[, duree := .N, by = .(station_id, rleid(station_id, haut))]
d2[haut & duree <= 2, `:=`(retrait = "pic_isole", pm25_mean = NA)]

## Mediane du reseau a chaque instant, apres nettoyage
d2[, reseau := median(pm25_mean, na.rm = TRUE), by = period_start]
d2[, c("ecart.AB", "haut", "duree") := NULL]

## Verifications
table(d2$retrait)                                          # valeurs retirees par regle
sum(!is.na(d2$pm25_mean))                                  # valeurs valides restantes


###########################################################
## Etape 3 : capteurs defaillants et stations (d3)       ##
###########################################################

d3 <- copy(d2)

## 3a. Zero suspect : le capteur lit 0 alors que le reseau depasse 3 ug/m3
d3[!is.na(pm25_mean) & pm25_mean == 0 & reseau > 3,
   `:=`(retrait = "zero_suspect", pm25_mean = NA)]

## Bilan par station
bilan.stations <- d3[, .(nom            = nom[1],
                         horaire        = horaire[1],
                         n.valides      = sum(!is.na(pm25_mean)),
                         zeros.suspects = sum(retrait %in% "zero_suspect")),
                     by = station_id]
bilan.stations[, part.zeros.suspects := zeros.suspects / (n.valides + zeros.suspects)]
bilan.stations[, couverture := n.valides / ifelse(horaire, 8760, 17520)]

## 3b. Capteur bloque : plus de 10 % de zeros suspects
## 3c. Couverture : moins de 50 % de l'annee en valeurs valides
bilan.stations[, exclusion := ifelse(part.zeros.suspects > 0.10, "capteur_bloque",
                              ifelse(couverture < 0.50, "couverture_faible", ""))]
d3 <- d3[station_id %in% bilan.stations[exclusion == "", station_id]]

## Mediane du reseau recalculee avec les stations gardees
d3[, reseau := median(pm25_mean, na.rm = TRUE), by = period_start]

## Verifications
table(d3$retrait)                                          # valeurs retirees par regle
table(bilan.stations$exclusion)                            # stations gardees ("") ou retirees
bilan.stations[exclusion != "", .(station_id, nom, exclusion,
                                   zeros = round(part.zeros.suspects, 2),
                                   couverture = round(couverture, 2))][order(exclusion)]
table(unique(d3[, .(station_id, type_instrument)])$type_instrument)


#############################################
## Etape 4 : moyennes journalieres (d4)    ##
#############################################

## 4a-4b. Une ligne par station et par jour local (heure de Quebec)
d4 <- d3[, .(nom = nom[1], type_instrument = type_instrument[1],
             lat = lat[1], long = long[1], horaire = horaire[1],
             n.valides = sum(!is.na(pm25_mean)),
             pm25      = mean(pm25_mean, na.rm = TRUE)),
         by = .(station_id, date = as.Date(heure_locale, tz = "America/Toronto"))]
d4 <- d4[year(date) == 2025]                               # retire le soir du 31 dec. 2024

## 4c. Jour valide : au moins 75 % des creneaux attendus (EPA : 18 h sur 24).
##     Creneaux : 2 par heure (1 pour les stations horaires) ;
##     le 9 mars compte 23 h et le 2 novembre 25 h (changements d'heure)
d4[, heures := ifelse(date == as.Date("2025-03-09"), 23,
               ifelse(date == as.Date("2025-11-02"), 25, 24))]
d4[, part.mesuree := n.valides / (heures * ifelse(horaire, 1, 2))]
d4 <- d4[part.mesuree >= 0.75]

## 4d. Jour beaucoup trop bas : moyenne < 10 % de la mediane du reseau ce jour-la,
##     alors que le reseau depasse 3 ug/m3 (meme logique que 3a, a l'echelle du jour)
d4[, reseau := median(pm25), by = date]
d4 <- d4[!(pm25 < 0.10 * reseau & reseau > 3)]

## Mediane du reseau du jour, recalculee avec les jours gardes
d4[, reseau := median(pm25), by = date]

## 4e. Variables de temps pour le modele
saisons <- c("hiver", "hiver", "printemps", "printemps", "printemps", "ete",
             "ete", "ete", "automne", "automne", "automne", "hiver")
jours   <- c("dimanche", "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi")
d4[, mois := month(date)]
d4[, saison := factor(saisons[mois], levels = c("hiver", "printemps", "ete", "automne"))]
d4[, jour.semaine := factor(jours[wday(date)], levels = jours[c(2:7, 1)])]

d4[, c("horaire", "heures") := NULL]
setorder(d4, station_id, date)

## Verifications
nrow(d4)                                                   # station-jours valides
summary(d4[, .N, by = station_id]$N)                       # jours valides par station
summary(d4[, .N, by = date]$N)                             # stations valides par jour
summary(d4[, .(pm25, reseau)])


##############################################
## Etape 5 : sites et episodes (d5)         ##
##############################################

## 5a. Paires d'instruments a moins de 100 m l'un de l'autre
st <- d4[, .(type_instrument = type_instrument[1], lat = lat[1], long = long[1],
             n.jours = .N), by = station_id]
paires <- CJ(a = st$station_id, b = st$station_id)[a < b]
paires <- merge(paires, st[, .(a = station_id, lat.a = lat, long.a = long)], by = "a")
paires <- merge(paires, st[, .(b = station_id, lat.b = lat, long.b = long)], by = "b")
paires[, distance := 6371000 * pi / 180 *
         sqrt(((long.b - long.a) * cos(lat.a * pi / 180))^2 + (lat.b - lat.a)^2)]
paires <- paires[distance < 100, .(a, b, distance = round(distance))]

## 5b. On regroupe seulement si les deux instruments bougent de la meme facon :
##     correlation de Spearman >= 0.95 (jours communs) et niveaux semblables
##     (ratio median b / a entre 0.8 et 1.25)
large <- dcast(d4, date ~ station_id, value.var = "pm25")
for (k in seq_len(nrow(paires))) {
  x <- large[[as.character(paires$a[k])]]
  y <- large[[as.character(paires$b[k])]]
  ok <- !is.na(x) & !is.na(y)
  paires[k, spearman := cor(x[ok], y[ok], method = "spearman")]
  paires[k, ratio := median(y[ok] / pmax(x[ok], 0.1))]
}
paires[, regrouper := spearman >= 0.95 & ratio >= 0.8 & ratio <= 1.25]

## Un site = un groupe d'instruments regroupes (sinon, l'instrument seul)
st[, site_id := station_id]
for (k in which(paires$regrouper)) {
  ids <- st[station_id %in% c(paires$a[k], paires$b[k]), site_id]
  st[site_id %in% ids, site_id := min(ids)]
}

## 5c. Priorite dans un site : officiel, puis experimental, puis citoyen ;
##     a egalite, l'instrument qui a le plus de jours valides
st[, rang := match(type_instrument, c("officiel", "experimental", "citoyen"))]
setorder(st, site_id, rang, -n.jours)
st[, priorite := seq_len(.N), by = site_id]
st[, site_id := station_id[1], by = site_id]                # le site prend le numero de son instrument prioritaire

d5 <- merge(d4, st[, .(station_id, site_id, priorite)], by = "station_id")
setorder(d5, site_id, date, priorite)
d5 <- d5[!duplicated(d5[, .(site_id, date)])]              # un instrument par site et par jour
setnames(d5, "station_id", "instrument")

## Nom et position du site : ceux de son instrument prioritaire
d5[, c("nom", "lat", "long") := NULL]
d5 <- merge(d5, d4[, .(site_id = station_id, nom = nom[1], lat = lat[1], long = long[1]),
                   by = station_id][, !"station_id"], by = "site_id")

## 5d. Mediane du reseau recalculee : chaque site compte une seule fois
d5[, reseau := median(pm25), by = date]

## 5e. Drapeaux d'episodes (rien n'est retire)
##     regional : mediane du reseau > 15 ug/m3 (feux de foret, inversions)
##     local    : site > reseau + 15 ug/m3 alors que le reseau est < 10
d5[, episode.regional := reseau > 15]
d5[, episode.local := pm25 - reseau > 15 & reseau < 10]

d5[, priorite := NULL]
setcolorder(d5, c("site_id", "nom", "instrument", "type_instrument", "lat", "long",
                  "date", "pm25", "reseau", "episode.regional", "episode.local"))
setorder(d5, site_id, date)

## Verifications
paires                                                     # paires proches et decision
st[site_id != station_id | site_id %in% st[site_id != station_id, site_id],
   .(site_id, station_id, type_instrument, priorite)]      # composition des sites regroupes
length(unique(d5$site_id))                                 # nombre de sites
nrow(d5)                                                   # site-jours
d5[, .N, by = .(site_id, instrument)][site_id %in% st[priorite > 1, site_id]]
length(unique(d5[episode.regional == TRUE, date]))         # jours d'episode regional
d5[episode.local == TRUE, .N, by = .(site_id, nom)][order(-N)]


##############################################
## Etape 6 : meteo journaliere (d6)         ##
##############################################
## Meteo ECCC de l'aeroport Jean-Lesage, la meme pour tous les sites
##   - horaire : QUEBEC INTL A (stationID 51457) : temperature, rosee,
##     humidite relative, vent, pression (heure normale de l'Est, UTC-5)
##   - precipitations journalieres : QUEBEC/JEAN LESAGE INTL (stationID 26892)
## Sorties dans data/meteo/ : eccc_quebec_jour_2025.csv et .rds
## Le telechargement (acces Internet requis) n'est fait que si le CSV
## n'existe pas encore ; supprimer le fichier pour le refaire.
dossier.meteo <- "data/meteo"
fichier.meteo <- file.path(dossier.meteo, "eccc_quebec_jour_2025.csv")
dir.create(dossier.meteo, recursive = TRUE, showWarnings = FALSE)

if (!file.exists(fichier.meteo)) {
  annee <- 2025
  url.eccc <- function(station, mois, pas) {
    sprintf(paste0("https://climate.weather.gc.ca/climate_data/bulk_data_e.html?format=csv",
                   "&stationID=%d&Year=%d&Month=%d&Day=1&timeframe=%d&submit=Download+Data"),
            station, annee, mois, pas)
  }

  ## Donnees horaires
  ## Un fichier par mois. fill = TRUE : certaines lignes du CSV ECCC sont
  ## incompletes, et sans cela fread s'arrete avant la fin du mois.
  h <- rbindlist(lapply(1:12, function(m) fread(url.eccc(51457, m, 1), encoding = "UTF-8",
                                                fill = TRUE)))
  ## Noms reperes par leur debut : le symbole degre de "Temp (°C)" peut mal
  ## passer selon l'encodage de la session R
  colonne <- function(debut) names(h)[startsWith(names(h), debut)][1]
  setnames(h, sapply(c("Date/Time (LST)", "Temp (", "Dew Point Temp (", "Rel Hum (",
                       "Wind Dir (", "Wind Spd (", "Stn Press ("), colonne),
           c("lst", "temp", "rosee", "hr", "dir", "vent", "pression"))
  h[, utc := as.POSIXct(lst, tz = "UTC") + 5 * 3600]          # LST = UTC-5
  h[, date := as.Date(format(utc, tz = "America/Toronto", "%Y-%m-%d"))]
  h <- h[year(date) == annee]
  angle <- ifelse(!is.na(h$dir) & h$dir > 0, h$dir * 10 * pi / 180, NA)
  h[, `:=`(u = vent * sin(angle), v = vent * cos(angle))]

  ## Moyennes journalieres
  meteo.jour <- h[, .(heures_mesurees = .N,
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
  ## En journalier, ECCC renvoie toute l'annee a chaque requete : un seul
  ## telechargement (sinon chaque date est repetee 12 fois)
  p <- fread(url.eccc(26892, 1, 2), encoding = "UTF-8", fill = TRUE)
  p <- p[, .(date = as.Date(`Date/Time`), precip_mm = `Total Precip (mm)`)]
  p <- unique(p[year(date) == annee], by = "date")
  meteo.jour <- merge(meteo.jour, p, by = "date", all.x = TRUE)

  ## Ecriture (CSV + RDS)
  numeriques <- names(meteo.jour)[sapply(meteo.jour, is.double)]
  meteo.jour[, (numeriques) := lapply(.SD, round, 2), .SDcols = numeriques]
  fwrite(meteo.jour, fichier.meteo)
  saveRDS(meteo.jour, file.path(dossier.meteo, "eccc_quebec_jour_2025.rds"))
  print(nrow(meteo.jour))                                  # 365 jours attendus
  rm(h, p, angle, meteo.jour)
}

meteo <- fread(fichier.meteo,
               select = c("date", "temp_moy", "hr_moy", "vent_moy", "precip_mm"))
meteo[, date := as.Date(date)]

stopifnot(!anyDuplicated(meteo$date))                     # une ligne par jour
d6 <- merge(d5, meteo, by = "date", all.x = TRUE)

## La pluie est tres asymetrique (beaucoup de 0) : on prend le log
## Les 9 jours sans pluie mesuree restent NA (retires par le modele)
d6[, log.precip := log(precip_mm + 1)]

## Facteurs pour les effets aleatoires (1|site) + (1|jour)
d6[, site := factor(site_id)]
d6[, jour := factor(date)]
setcolorder(d6, c("site_id", "nom", "instrument", "type_instrument", "lat", "long", "date"))
setorder(d6, site_id, date)

## Verifications
nrow(d6) == nrow(d5)                                       # aucune ligne perdue
colSums(is.na(d6[, .(temp_moy, hr_moy, vent_moy, precip_mm)]))
summary(d6[, .(temp_moy, hr_moy, vent_moy, precip_mm)])

## Sauvegarde de d6 dans data/pm25/pm25.rds (lu par modele_pm25.R)
## Format RDS : garde les dates et les facteurs (saison, jour.semaine, site, jour)
dir.create("data/pm25", recursive = TRUE, showWarnings = FALSE)
saveRDS(d6, "data/pm25/pm25.rds")
