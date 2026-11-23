"""Nettoyage des données PM2.5 RevolvAir 2025 (pas de temps 30 min).

Étape 1 : charger le Parquet 30 min et garder les colonnes utiles.
Étape 2 : mettre à NaN les valeurs PM2.5 aberrantes (aucune ligne supprimée)
          et compter les valeurs retirées par station.
Étape 3 : retirer les stations défaillantes ou peu couvertes, ajouter la médiane du
          réseau, puis ajuster le modèle de distribution retenu : log-normale
          censurée à gauche sous 1 µg/m³, c.-à-d. un Tobit sur le log
          (voir modele_pm25.py pour la comparaison).
Étape 4 : imputation multiple avec ce Tobit (valeurs manquantes et valeurs sous le
          seuil), puis moyennes journalières, mensuelles, saisonnières et annuelles
          par station, combinées sur les jeux imputés.
Étape 5 : retirer l'effet régional. Chaque jour, on soustrait la médiane du réseau
          (feux, inversions, météo) pour garder l'écart local de chaque site, puis on
          fait la moyenne de cet écart par saison. Les stations redondantes (même site)
          sont fusionnées, retirées ou gardées selon MODE_REDONDANCE.

Les autres scripts (qqplot_pm25.py, modele_pm25.py) importent les fonctions d'ici.

Lecture seule des données d'origine. Sorties dans Code/data/ :
  - etape1_pm25_30min.parquet
  - etape2_pm25_30min_nettoye.parquet
  - etape2_retraits_par_station.csv
  - etape3_pm25_30min_filtre.parquet
  - etape3_stations.csv
  - etape3_lognormale_coefficients.csv
  - etape4_pm25_30min_impute.parquet   (une colonne pm25_imp_k par jeu imputé)
  - etape4_pm25_journalier.parquet
  - etape4_pm25_agrege.csv             (mois, saison, année)
  - etape5_pm25_jour_local.parquet     (écart local par site et par jour)
  - etape5_pm25_saisons.csv            (moyennes saisonnières par site)
  - etape5_pm25_mois.csv               (cible : écart local mensuel et pic mensuel par site)
Prérequis : pip install pandas pyarrow numpy scipy
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, stats

CODE = Path(__file__).resolve().parents[2]        # dossier Code/ (src/pm25_cleaning/ -> Code/)
RACINE = CODE.parent                               # dossier Projet revolvair/
SOURCE = RACINE / "revolvair_30min_mean_2025" / "30min_mean_2025.parquet"
DATA = CODE / "data"

COLONNES = [
    "station_id",             # identifiant (clé vers stations_with_data.csv)
    "station_name",
    "period_start",           # début de la fenêtre de 30 min
    "sample_count",           # nb de mesures brutes dans la fenêtre
    "pm25_mean",              # PM2.5 fusionné A/B, µg/m³ (variable cible)
    "pm25_n",                 # nb de mesures PM2.5 valides
    "hum_mean",               # humidité du capteur, %
    "temp_mean",              # température du capteur
    "pres_mean",              # pression
    "qc_pm25_invalid_count",  # nb de mesures rejetées par le QC de l'ETL
]

# Capteurs remplacés au même emplacement : nouvelle station → station d'origine.
# 414 (« av. Nicolet – 2796414 », à 85 m) remplace 160 (désactivée le 5 oct. 2025, relais le 10 oct.).
SUCCESSIONS = {414: 160}

# Paramètres de l'étape 2
PM25_MIN, PM25_MAX = 0.0, 500.0   # bornes physiques plausibles, µg/m³
PM25_N_MIN = 3                    # nb minimal de mesures dans une fenêtre de 30 min
FENETRE_MEDIANE = "24h"           # médiane mobile centrée, par station
PIC_ECART_MIN = 35.0              # µg/m³ au-dessus de la médiane mobile
PIC_FACTEUR_STATION = 4.0         # valeur > 4 × médiane mobile de la station
PIC_FACTEUR_RESEAU = 4.0          # valeur > 4 × médiane des autres stations au même moment
PIC_DUREE_MAX = 2                 # pic « isolé » : au plus 2 fenêtres consécutives (1 h)

# Paramètres de l'étape 3
ZERO_MAX = 0.5                    # part maximale de zéros exacts par station
COUVERTURE_MIN = 0.5              # part minimale de l'année couverte par des valeurs valides
SEUIL_DETECTION = 1.0             # µg/m³ ; en dessous, valeur traitée comme censurée
N_ECHANTILLON = 200_000           # lignes tirées au hasard pour ajuster le modèle
GRAINE = 0
# Standardisation fixe des covariables météo (mêmes constantes à l'ajustement et à la prédiction)
HUM_REF, HUM_ECHELLE = 60.0, 20.0     # %
TEMP_REF, TEMP_ECHELLE = 10.0, 13.0   # °C

# Paramètres de l'étape 4
N_IMPUTATIONS = 10
PART_MIN_JOUR = 0.75              # part minimale de créneaux réellement mesurés dans la journée
# Paramètres de l'étape 5
JOURS_MIN_SAISON = 30             # jours valides minimum pour qu'une moyenne saisonnière compte
JOURS_MIN_MOIS = 23               # mois valide : plus de 22 jours valides (environ 75 %)
# Stations au même endroit (< 100 m, r local ≥ 0,90, voir carte_capteurs_pm25.py) → station gardée.
# Les paires redondantes plus éloignées (6/545, 3-144/544, 445/429, de 1 à 1,5 km) restent
# des sites séparés : leur environnement diffère pour des rayons de canopée de 50 à 250 m.
REDONDANTS = {4: 543, 143: 543, 145: 554, 144: 3}
MODE_REDONDANCE = "fusionner"     # « fusionner », « retirer » ou « garder »
SAISONS = {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps", 5: "printemps",
           6: "ete", 7: "ete", 8: "ete", 9: "automne", 10: "automne", 11: "automne"}


def etape1_charger(source: Path = SOURCE) -> pd.DataFrame:
    """Charge le Parquet 30 min, garde les colonnes utiles, trie par station et date.
    Les capteurs de SUCCESSIONS sont mis bout à bout sous l'identifiant d'origine."""
    df = pd.read_parquet(source, columns=COLONNES)
    nom = df.drop_duplicates("station_id").set_index("station_id")["station_name"]
    succ = df["station_id"].isin(SUCCESSIONS)
    df.loc[succ, "station_id"] = df.loc[succ, "station_id"].map(SUCCESSIONS)
    df.loc[succ, "station_name"] = df.loc[succ, "station_id"].map(nom)
    return df.sort_values(["station_id", "period_start"]).reset_index(drop=True)


def _pics_isoles(df: pd.DataFrame) -> pd.Series:
    """Repère les pics courts qui dépassent largement la médiane mobile de la station
    alors que le reste du réseau ne bouge pas."""
    pm = df["pm25_mean"]

    # Médiane mobile centrée sur 24 h, par station (basée sur le temps, pas sur le nb de lignes)
    med_station = (
        df.set_index("period_start")
          .groupby("station_id")["pm25_mean"]
          .transform(lambda s: s.rolling(FENETRE_MEDIANE, center=True, min_periods=6).median())
          .to_numpy()
    )
    med_station = pd.Series(med_station, index=df.index)

    # Médiane du réseau au même instant
    med_reseau = df.groupby("period_start")["pm25_mean"].transform("median")

    candidat = (
        (pm - med_station > PIC_ECART_MIN)
        & (pm > PIC_FACTEUR_STATION * med_station.clip(lower=1))
        & (pm > PIC_FACTEUR_RESEAU * med_reseau.clip(lower=1))
    )

    # Ne garder que les épisodes courts (fenêtres consécutives d'une même station)
    nouvel_episode = candidat & ~candidat.groupby(df["station_id"]).shift(fill_value=False)
    episode = nouvel_episode.cumsum().where(candidat)
    duree = episode.map(episode.value_counts())
    return candidat & (duree <= PIC_DUREE_MAX)


def etape2_nettoyer(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Met à NaN les pm25_mean aberrantes, sans supprimer de lignes.

    Ajoute une colonne pm25_retrait qui donne la raison du retrait (vide si gardée).
    Retourne (données nettoyées, comptes de retraits par station).
    Les règles sont appliquées dans l'ordre ; une valeur n'est comptée qu'une fois.
    """
    df = df.copy()
    df["pm25_retrait"] = pd.Series(pd.NA, index=df.index, dtype="string")

    def retirer(masque: pd.Series, raison: str) -> None:
        masque = masque & df["pm25_mean"].notna()
        df.loc[masque, "pm25_retrait"] = raison
        df.loc[masque, "pm25_mean"] = float("nan")

    retirer((df["pm25_mean"] < PM25_MIN) | (df["pm25_mean"] > PM25_MAX), "hors_bornes")
    retirer(df["qc_pm25_invalid_count"] > 0, "qc_invalide")

    # pm25_n faible seulement pour les stations à 30 min (~12 mesures par fenêtre) ;
    # les stations horaires officielles n'ont qu'une mesure par fenêtre.
    sc_median = df.groupby("station_id")["sample_count"].transform("median")
    retirer((df["pm25_n"] < PM25_N_MIN) & (sc_median >= 6), "pm25_n_faible")

    retirer(_pics_isoles(df), "pic_isole")

    comptes = (
        df.groupby(["station_id", "station_name"])["pm25_retrait"]
          .value_counts()
          .unstack(fill_value=0)
    )
    for raison in ["hors_bornes", "qc_invalide", "pm25_n_faible", "pic_isole"]:
        if raison not in comptes:
            comptes[raison] = 0
    comptes = comptes[["hors_bornes", "qc_invalide", "pm25_n_faible", "pic_isole"]]
    comptes["total_retire"] = comptes.sum(axis=1)
    comptes["valeurs_restantes"] = df.groupby(["station_id", "station_name"])["pm25_mean"].count()
    comptes = comptes.reset_index().sort_values("total_retire", ascending=False)
    return df, comptes


def etape3_filtrer_stations(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retire les stations défaillantes ou trop peu couvertes, puis ajoute :
      - pm25_reseau : médiane PM2.5 des stations retenues au même instant ;
      - hum_c, temp_c : humidité et température du capteur, sinon médiane du réseau.
    Les vrais extrêmes sont conservés ; seules les erreurs ont été retirées à l'étape 2.
    Retourne (données des stations retenues, résumé par station)."""
    g = df.groupby("station_id")
    resume = pd.DataFrame({
        "station_name": g["station_name"].first(),
        "n_valides": g["pm25_mean"].count(),
        "part_zeros": g["pm25_mean"].apply(lambda s: (s == 0).mean()),
        # stations horaires officielles : 1 mesure par fenêtre, 8760 fenêtres possibles
        "horaire": g["sample_count"].median() <= 2,
    })
    resume["couverture"] = resume["n_valides"] / np.where(resume["horaire"], 8760, 17520)
    resume["raison_exclusion"] = np.select(
        [resume["part_zeros"] > ZERO_MAX, resume["couverture"] < COUVERTURE_MIN],
        ["trop_de_zeros", "couverture_faible"], default="")
    resume["retenue"] = resume["raison_exclusion"] == ""

    df = df[df["station_id"].isin(resume.index[resume["retenue"]])].copy()
    df["pm25_reseau"] = df.groupby("period_start")["pm25_mean"].transform("median")
    for v, nom in [("hum_mean", "hum_c"), ("temp_mean", "temp_c")]:
        df[nom] = df[v].fillna(df.groupby("period_start")[v].transform("median"))
    return df.reset_index(drop=True), resume.reset_index()


def matrice_covariables(df: pd.DataFrame, stations=None) -> pd.DataFrame:
    """Covariables du modèle : log(médiane du réseau), heure et saison (sin, cos),
    humidité et température standardisées, effet fixe par station.
    `stations` fixe la liste des stations (mêmes colonnes à l'ajustement et à la prédiction)."""
    heure = df["period_start"].dt.hour + df["period_start"].dt.minute / 60
    jour = df["period_start"].dt.dayofyear
    X = pd.DataFrame({
        "const": 1.0,
        "log_reseau": np.log(df["pm25_reseau"].clip(lower=0.1)),
        "heure_sin": np.sin(2 * np.pi * heure / 24), "heure_cos": np.cos(2 * np.pi * heure / 24),
        "saison_sin": np.sin(2 * np.pi * jour / 365.25), "saison_cos": np.cos(2 * np.pi * jour / 365.25),
        "hum": df["hum_c"], "temp": df["temp_c"],
    }, index=df.index)
    X["hum"] = (X["hum"] - HUM_REF) / HUM_ECHELLE
    X["temp"] = (X["temp"] - TEMP_REF) / TEMP_ECHELLE
    if stations is None:
        stations = sorted(df["station_id"].unique())
    cat = pd.Categorical(df["station_id"], categories=sorted(stations))
    effets = pd.get_dummies(cat, prefix="st", drop_first=True, dtype=float)
    effets.index = df.index
    return pd.concat([X, effets], axis=1)


def matrice_imputation(df: pd.DataFrame, stations=None) -> pd.DataFrame:
    """Covariables de l'imputation : celles de matrice_covariables, plus une pente propre à
    chaque station sur log(médiane du réseau). Retenu après un test sur 10 % de valeurs masquées
    (blocs de 3 h) : erreur et biais du niveau par station nettement plus faibles qu'avec une
    pente commune ou avec les k stations voisines."""
    X = matrice_covariables(df, stations)
    st_cols = [c for c in X.columns if c.startswith("st_")]
    pentes = X[st_cols].mul(X["log_reseau"], axis=0).add_prefix("pente_")
    return pd.concat([X, pentes], axis=1)


def echantillon_modele(df: pd.DataFrame, n_echantillon: int = N_ECHANTILLON) -> pd.DataFrame:
    """Lignes complètes tirées au hasard (graine fixe) pour ajuster les modèles."""
    d = df.dropna(subset=["pm25_mean", "pm25_reseau", "hum_c", "temp_c"])
    return d.sample(n=min(n_echantillon, len(d)), random_state=GRAINE)


def _ajuster_tobit(X: np.ndarray, y: np.ndarray, c: float, depart=None, Z=None):
    """Maximum de vraisemblance du Tobit sur le log : log(y) ~ N(X·beta, sigma),
    censuré à gauche en log(c).
    Si Z est donné, l'écart-type varie selon les lignes : log(sigma) = Z·gamma
    (par ex. un sigma par station). Sinon sigma est commun.
    Retourne le résultat de scipy.optimize ; theta = [beta, gamma]."""
    cens = y < c
    ly = np.log(np.where(cens, c, y))
    if Z is None:
        Z = np.ones((len(y), 1))
    p = X.shape[1]

    def nll(theta):
        beta, gamma = theta[:p], theta[p:]
        log_s = Z @ gamma
        s = np.exp(log_s)
        z = (ly - X @ beta) / s
        log_p = stats.norm.logcdf(z[cens])
        ll = (stats.norm.logpdf(z[~cens]) - log_s[~cens] - ly[~cens]).sum() + log_p.sum()
        lam = np.exp(stats.norm.logpdf(z[cens]) - log_p)
        g_eta = np.empty_like(z)
        g_eta[~cens] = z[~cens] / s[~cens]
        g_eta[cens] = -lam / s[cens]
        g_s = np.empty_like(z)
        g_s[~cens] = z[~cens] ** 2 - 1
        g_s[cens] = -z[cens] * lam
        return -ll, -np.r_[X.T @ g_eta, Z.T @ g_s]

    if depart is None:
        depart = np.r_[np.linalg.lstsq(X, ly, rcond=None)[0], np.zeros(Z.shape[1])]
    return optimize.minimize(nll, depart, jac=True, method="L-BFGS-B", options={"maxiter": 5000})


def etape3_ajuster_lognormale(df: pd.DataFrame, c: float = SEUIL_DETECTION,
                              n_echantillon: int = N_ECHANTILLON) -> dict:
    """Ajuste log(PM2.5) ~ N(X·beta, sigma) avec censure à gauche : toute valeur < c
    (zéros compris) compte seulement comme « sous le seuil ».
    Retourne les coefficients, sigma, la log-vraisemblance et l'AIC."""
    d = echantillon_modele(df, n_echantillon)
    Xdf = matrice_covariables(d, df["station_id"].unique())
    X = Xdf.to_numpy(float)
    y = d["pm25_mean"].to_numpy(float)
    cens = y < c
    res = _ajuster_tobit(X, y, c)
    n_par = X.shape[1] + 1
    return {
        "coefficients": pd.Series(res.x[:-1], index=Xdf.columns, name="beta"),
        "sigma": float(np.exp(res.x[-1])),
        "loglik": float(-res.fun),
        "aic": float(2 * n_par + 2 * res.fun),
        "n": len(y),
        "part_censuree": float(cens.mean()),
        "converge": bool(res.success),
    }


def _grille_complete(df3: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Tous les créneaux de 2025 pour chaque station retenue : 30 min pour les capteurs,
    1 h pour les stations officielles (avec leur décalage de minutes propre)."""
    morceaux = []
    for _, st in stations[stations["retenue"]].iterrows():
        sid = st["station_id"]
        if st["horaire"]:
            minute = df3.loc[df3["station_id"] == sid, "period_start"].dt.minute.mode().iloc[0]
            t = pd.date_range(f"2025-01-01 00:{minute:02d}", "2025-12-31 23:59", freq="1h")
        else:
            t = pd.date_range("2025-01-01 00:00", "2025-12-31 23:30", freq="30min")
        morceaux.append(pd.DataFrame({"station_id": sid, "period_start": t,
                                      "creneaux_jour": 24 if st["horaire"] else 48}))
    grille = pd.concat(morceaux, ignore_index=True)
    grille["period_start"] = grille["period_start"].astype(df3["period_start"].dtype)
    obs = df3[["station_id", "period_start", "station_name", "pm25_mean", "hum_mean", "temp_mean"]]
    grille = grille.merge(obs, on=["station_id", "period_start"], how="left")
    grille["station_name"] = grille["station_id"].map(
        stations.set_index("station_id")["station_name"])
    # covariables du réseau au même instant (disponibles même si la station ne mesure pas)
    reseau = df3.groupby("period_start")[["pm25_mean", "hum_mean", "temp_mean"]].median()
    grille["pm25_reseau"] = grille["period_start"].map(reseau["pm25_mean"])
    grille["hum_c"] = grille["hum_mean"].fillna(grille["period_start"].map(reseau["hum_mean"]))
    grille["temp_c"] = grille["temp_mean"].fillna(grille["period_start"].map(reseau["temp_mean"]))
    return grille


def etape4_imputer(df3: pd.DataFrame, stations: pd.DataFrame, n_imputations: int = N_IMPUTATIONS,
                   c: float = SEUIL_DETECTION) -> pd.DataFrame:
    """Imputation multiple avec le Tobit sur le log (pente par station, voir matrice_imputation).

    pm25_statut : « observee » (≥ c), « sous_seuil » (< c, zéros compris), « manquante »,
    « non_imputable » (manquante sans covariables du réseau à cet instant) ou
    « sous_seuil_brut » (< c sans covariables : valeur brute gardée)
    Pour chaque jeu k, les paramètres sont réestimés sur un rééchantillon bootstrap
    (incertitude des paramètres), puis :
      - manquante  : tirage dans N(X·beta, sigma), puis exp ;
      - sous_seuil : tirage dans cette normale tronquée sous log(c) ;
      - observee   : valeur gardée telle quelle.
    Le résultat de chaque jeu est dans pm25_imp_k."""
    grille = _grille_complete(df3, stations)
    liste = stations.loc[stations["retenue"], "station_id"].tolist()
    X = matrice_imputation(grille, liste).to_numpy(float)
    ok = ~np.isnan(X).any(axis=1)
    y = grille["pm25_mean"].to_numpy(float)
    grille["pm25_statut"] = np.select(
        [np.isnan(y) & ~ok, np.isnan(y), (y < c) & ok, y < c],
        ["non_imputable", "manquante", "sous_seuil", "sous_seuil_brut"], default="observee")
    manq = (grille["pm25_statut"] == "manquante").to_numpy()
    sous = (grille["pm25_statut"] == "sous_seuil").to_numpy()

    # échantillon d'ajustement et estimation de départ
    ech = echantillon_modele(df3)
    Xe = matrice_imputation(ech, liste).to_numpy(float)
    ye = ech["pm25_mean"].to_numpy(float)
    base = _ajuster_tobit(Xe, ye, c).x
    rng = np.random.default_rng(GRAINE)
    for k in range(1, n_imputations + 1):
        b = rng.integers(0, len(ye), len(ye))                 # bootstrap
        theta = _ajuster_tobit(Xe[b], ye[b], c, depart=base).x
        beta, sigma = theta[:-1], np.exp(theta[-1])
        imp = y.copy()
        eta_m = X[manq] @ beta
        imp[manq] = np.exp(eta_m + sigma * rng.standard_normal(manq.sum()))
        eta_s = X[sous] @ beta
        p_seuil = stats.norm.cdf((np.log(c) - eta_s) / sigma)
        u = rng.uniform(0, p_seuil)
        imp[sous] = np.exp(eta_s + sigma * stats.norm.ppf(np.clip(u, 1e-300, None)))
        grille[f"pm25_imp_{k}"] = imp
        print(f"  jeu {k}/{n_imputations} : sigma = {sigma:.3f}, coef. réseau = {beta[1]:.3f}")
    return grille


def etape4_agreger(grille: pd.DataFrame, part_min_jour: float = PART_MIN_JOUR):
    """Moyennes journalières, puis par mois, saison et année, combinées sur les jeux imputés.

    Un jour est valide si au moins `part_min_jour` de ses créneaux sont réellement
    mesurés (observee ou sous_seuil) ; les créneaux restants sont comblés par imputation.
    Pour chaque statistique : moyenne sur les jeux (_moy) et écart-type entre jeux
    (_ecart_imp, incertitude due à l'imputation).
    Retourne (table journalière, table agrégée)."""
    cols = [c for c in grille.columns if c.startswith("pm25_imp_")]
    g = grille.assign(
        date=grille["period_start"].dt.normalize(),
        mesure=grille["pm25_statut"].isin(["observee", "sous_seuil", "sous_seuil_brut"]),
        impute=grille["pm25_statut"].isin(["manquante", "sous_seuil"]),
        manquante=grille["pm25_statut"].isin(["manquante", "non_imputable"]))
    cles = ["station_id", "station_name", "date"]
    jour = g.groupby(cles).agg(creneaux=("creneaux_jour", "first"), n_mesures=("mesure", "sum"),
                               part_imputee=("impute", "mean"), part_manquante=("manquante", "mean"))
    jour[cols] = g.groupby(cles)[cols].mean()
    jour["valide"] = jour["n_mesures"] >= part_min_jour * jour["creneaux"]
    jour = jour.reset_index()
    jour["pm25_jour_moy"] = jour[cols].mean(axis=1)
    jour["pm25_jour_ecart_imp"] = jour[cols].std(axis=1)

    v = jour[jour["valide"]].copy()
    v["mois"] = v["date"].dt.strftime("%Y-%m")
    v["saison"] = v["date"].dt.month.map(SAISONS)
    v["annee"] = v["date"].dt.year.astype(str)
    tables = []
    for type_periode in ["mois", "saison", "annee"]:
        k = ["station_id", "station_name", type_periode]
        grp = v.groupby(k)
        t = grp.agg(n_jours_valides=("date", "size"), part_imputee=("part_imputee", "mean"))
        moy = grp[cols].mean()
        med = grp[cols].median()
        t["pm25_moyenne"] = moy.mean(axis=1)
        t["pm25_moyenne_ecart_imp"] = moy.std(axis=1)
        t["pm25_mediane"] = med.mean(axis=1)
        t["pm25_mediane_ecart_imp"] = med.std(axis=1)
        t = t.reset_index().rename(columns={type_periode: "periode"})
        t.insert(2, "type_periode", type_periode)
        tables.append(t)
    agrege = pd.concat(tables, ignore_index=True)
    jour = jour.drop(columns=cols)
    return jour, agrege


def etape5_effet_local(jour: pd.DataFrame, mode: str = MODE_REDONDANCE,
                       jours_min: int = JOURS_MIN_SAISON):
    """Retire l'effet régional et calcule la cible saisonnière par site.

    1. Sites : chaque station est un site, sauf les stations de REDONDANTS, qui sont
       fusionnées avec la station gardée (moyenne des instruments le même jour),
       retirées, ou gardées à part, selon `mode`.
    2. Réseau : médiane des sites, chaque jour, sur les jours valides.
    3. Écart local du jour = moyenne du site − médiane du réseau (µg/m³), et aussi en
       rapport log(site / réseau). Comme l'écart est pris le même jour, une saison
       incomplète ne biaise plus le résultat (un site qui manque les jours de feux
       est comparé au réseau sur ses propres jours).
    4. Par site et par saison : nombre de jours valides, moyenne PM2.5, moyenne du
       réseau sur ces jours, écart local moyen et médian, rapport log moyen ;
       `suffisante` si au moins `jours_min` jours valides.
    Retourne (table journalière par site, table saisonnière par site)."""
    if mode not in ("fusionner", "retirer", "garder"):
        raise ValueError(mode)
    v = jour[jour["valide"]].copy()
    if mode == "retirer":
        v = v[~v["station_id"].isin(REDONDANTS)]
    v["site_id"] = v["station_id"].map(REDONDANTS).fillna(v["station_id"]).astype(int) \
        if mode == "fusionner" else v["station_id"]
    noms = jour.drop_duplicates("station_id").set_index("station_id")["station_name"]
    site = (v.groupby(["site_id", "date"])
              .agg(pm25=("pm25_jour_moy", "mean"), n_instruments=("station_id", "nunique"),
                   ecart_imp=("pm25_jour_ecart_imp", "mean"))
              .reset_index())
    site["site_name"] = site["site_id"].map(noms)
    site["pm25_reseau"] = site.groupby("date")["pm25"].transform("median")
    site["ecart_local"] = site["pm25"] - site["pm25_reseau"]
    site["log_rapport"] = np.log(site["pm25"].clip(lower=0.1) / site["pm25_reseau"].clip(lower=0.1))
    site["saison"] = site["date"].dt.month.map(SAISONS)

    g = site.groupby(["site_id", "site_name", "saison"])
    saisons = g.agg(n_jours_valides=("date", "size"), n_instruments=("n_instruments", "max"),
                    pm25_moyenne=("pm25", "mean"), reseau_moyenne=("pm25_reseau", "mean"),
                    ecart_local_moyen=("ecart_local", "mean"),
                    ecart_local_median=("ecart_local", "median"),
                    log_rapport_moyen=("log_rapport", "mean")).reset_index()
    saisons["suffisante"] = saisons["n_jours_valides"] >= jours_min
    saisons["changement_capteur"] = saisons["site_id"].isin(SUCCESSIONS.values())
    ordre = {"hiver": 0, "printemps": 1, "ete": 2, "automne": 3}
    saisons = saisons.sort_values(["site_id", "saison"], key=lambda c: c.map(ordre) if c.name == "saison" else c)
    return site, saisons.reset_index(drop=True)


def etape5_mensuel(site: pd.DataFrame, jours_min: int = JOURS_MIN_MOIS) -> pd.DataFrame:
    """Écart local et pic par site et par mois, à partir de la table journalière de
    etape5_effet_local. Sert à comparer, pour chaque site, les mois avec feuilles
    (juin à septembre) aux mois sans feuilles (novembre à avril).
      - ecart_local_moyen : moyenne des écarts journaliers au réseau ;
      - pic_pm25 : plus forte moyenne journalière du mois ;
      - pic_ecart_local : plus fort écart journalier au réseau du mois ;
      - valide : au moins `jours_min` jours valides."""
    s = site.assign(mois=site["date"].dt.month)
    g = s.groupby(["site_id", "site_name", "mois"])
    t = g.agg(n_jours_valides=("date", "size"), n_instruments=("n_instruments", "max"),
              pm25_moyenne=("pm25", "mean"), reseau_moyenne=("pm25_reseau", "mean"),
              ecart_local_moyen=("ecart_local", "mean"),
              ecart_local_median=("ecart_local", "median"),
              log_rapport_moyen=("log_rapport", "mean"),
              pic_pm25=("pm25", "max"), pic_ecart_local=("ecart_local", "max")).reset_index()
    t["saison"] = t["mois"].map(SAISONS)
    t["feuilles"] = np.select([t["mois"].between(6, 9), t["mois"].isin([11, 12, 1, 2, 3, 4])],
                              ["avec", "sans"], default="transition")
    t["valide"] = t["n_jours_valides"] >= jours_min
    t["changement_capteur"] = t["site_id"].isin(SUCCESSIONS.values())
    return t


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)

    # Étape 1
    df = etape1_charger()
    print(f"Étape 1 : {len(df):,} lignes, {df.shape[1]} colonnes, {df.station_id.nunique()} stations")
    print(f"Période : {df.period_start.min()} → {df.period_start.max()}")
    df.to_parquet(DATA / "etape1_pm25_30min.parquet", index=False)

    # Étape 2
    avant = df["pm25_mean"].notna().sum()
    df2, comptes = etape2_nettoyer(df)
    apres = df2["pm25_mean"].notna().sum()
    print(f"\nÉtape 2 : pm25_mean non nulles {avant:,} → {apres:,} ({avant - apres:,} retirées, "
          f"{(avant - apres) / avant:.2%})")
    print(df2["pm25_retrait"].value_counts().to_string())
    print("\n10 stations les plus touchées :")
    print(comptes.head(10).to_string(index=False))

    df2.to_parquet(DATA / "etape2_pm25_30min_nettoye.parquet", index=False)
    comptes.to_csv(DATA / "etape2_retraits_par_station.csv", index=False)

    # Étape 3
    df3, stations = etape3_filtrer_stations(df2)
    print(f"\nÉtape 3 : {stations['retenue'].sum()} stations retenues sur {len(stations)}")
    print(stations.loc[~stations["retenue"], "raison_exclusion"].value_counts().to_string())
    print(f"Lignes : {len(df3):,}  ·  zéros exacts : {(df3['pm25_mean'].dropna() == 0).mean():.1%}")
    df3.to_parquet(DATA / "etape3_pm25_30min_filtre.parquet", index=False)
    stations.to_csv(DATA / "etape3_stations.csv", index=False)

    modele = etape3_ajuster_lognormale(df3)
    print(f"\nLog-normale censurée < {SEUIL_DETECTION:g} µg/m³ : n = {modele['n']:,}, "
          f"censurées = {modele['part_censuree']:.1%}, sigma = {modele['sigma']:.3f}, "
          f"AIC = {modele['aic']:,.0f}, convergé = {modele['converge']}")
    print(modele["coefficients"].iloc[:8].round(3).to_string())
    modele["coefficients"].to_csv(DATA / "etape3_lognormale_coefficients.csv")

    # Étape 4
    print(f"\nÉtape 4 : imputation multiple ({N_IMPUTATIONS} jeux)")
    grille = etape4_imputer(df3, stations)
    print(grille["pm25_statut"].value_counts().to_string())
    grille.to_parquet(DATA / "etape4_pm25_30min_impute.parquet", index=False)
    jour, agrege = etape4_agreger(grille)
    print(f"Jours valides : {jour['valide'].sum():,} / {len(jour):,} ({jour['valide'].mean():.1%})")
    annee = agrege[agrege["type_periode"] == "annee"].sort_values("pm25_moyenne")
    print("\nMoyennes annuelles (5 plus basses et 5 plus hautes) :")
    print(pd.concat([annee.head(), annee.tail()]).round(3).to_string(index=False))
    jour.to_parquet(DATA / "etape4_pm25_journalier.parquet", index=False)
    agrege.to_csv(DATA / "etape4_pm25_agrege.csv", index=False)

    # Étape 5
    site, saisons = etape5_effet_local(jour)
    ok = saisons[saisons["suffisante"]]
    print(f"\nÉtape 5 ({MODE_REDONDANCE} les redondantes) : {site['site_id'].nunique()} sites, "
          f"{len(ok)} / {len(saisons)} saisons-sites avec ≥ {JOURS_MIN_SAISON} jours valides")
    print(ok.groupby("saison")[["pm25_moyenne", "ecart_local_moyen"]].agg(["mean", "std"]).round(2).to_string())
    site.to_parquet(DATA / "etape5_pm25_jour_local.parquet", index=False)
    saisons.to_csv(DATA / "etape5_pm25_saisons.csv", index=False)
    mois = etape5_mensuel(site)
    print(f"Mois valides (≥ {JOURS_MIN_MOIS} jours) : {mois['valide'].sum()} / {len(mois)} sites-mois")
    mois.to_csv(DATA / "etape5_pm25_mois.csv", index=False)
    print(f"\nÉcrit dans {DATA}")
