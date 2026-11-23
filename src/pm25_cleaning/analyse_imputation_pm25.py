"""Diagnostic : pour quelles stations l'imputation de l'étape 4 est-elle peu fiable ?

Entrées (produites par download_pm25.py) :
  Code/data/etape4_pm25_30min_impute.parquet, Code/data/etape4_pm25_agrege.csv
Sorties :
  Code/data/analyse_imputation_stations.csv   (une ligne par station, avec les signalements)
  Code/figures/analyse_imputation.png
Prérequis : pip install pandas pyarrow scipy matplotlib

Les parts sont calculées sur les JOURS VALIDES (≥ 75 % de créneaux mesurés), c'est-à-dire
sur ce qui entre réellement dans les moyennes de l'étape 4. Sur ces jours, les manquantes
sont au plus 25 % par construction ; le risque principal vient des valeurs sous le seuil.

Critères, par station :
  1. Part imputée = manquantes + sous le seuil (comptées séparément) : à surveiller
     au-dessus de PLAFOND_IMPUTE (30 %).
  2. Part sous le seuil : à écarter au-dessus de PLAFOND_SOUS_SEUIL (50 %) ; la majorité des
     valeurs est alors inventée entre 0 et 1 µg/m³ et le niveau dépend surtout du seuil.
  3. Trous non aléatoires :
     - saison peu couverte : moins de JOURS_MIN_SAISON jours valides dans une saison. La
       moyenne annuelle est alors biaisée (l'été, avec les feux, est 2 à 3 fois plus élevé) ;
     - rapport entre le taux de trous pendant les épisodes régionaux (médiane du réseau
       au-dessus de son 90e centile, ex. feux) et le reste du temps ;
     - le V de Cramér « manquante × mois » est donné à titre indicatif.
  4. Lien avec le réseau : corrélation de Spearman entre la station et la médiane du réseau
     (valeurs mesurées seulement). Une station qui suit mal le réseau est mal imputée,
     puisque le modèle s'appuie sur cette médiane.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from download_pm25 import DATA, CODE, PART_MIN_JOUR, SAISONS

FIGURES = CODE / "figures"
PLAFOND_IMPUTE = 0.30
PLAFOND_SOUS_SEUIL = 0.50
JOURS_MIN_SAISON = 45       # jours valides minimum par saison (sur ~90)
RAPPORT_EPISODES = 1.5      # trous 1,5 fois plus fréquents pendant les épisodes régionaux
CORR_MIN = 0.6              # corrélation de Spearman minimale avec la médiane du réseau


def diagnostiquer(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["manquante"] = g["pm25_statut"].isin(["manquante", "non_imputable"])
    g["sous_seuil"] = g["pm25_statut"] == "sous_seuil"
    g["mois"] = g["period_start"].dt.month
    g["date"] = g["period_start"].dt.normalize()
    mesure = g.groupby(["station_id", "date"])["manquante"].transform(lambda m: (~m).mean())
    g["jour_valide"] = mesure >= PART_MIN_JOUR
    seuil_episode = g.drop_duplicates("period_start")["pm25_reseau"].quantile(0.90)
    g["episode"] = g["pm25_reseau"] > seuil_episode

    lignes = []
    for (sid, nom), s in g.groupby(["station_id", "station_name"]):
        tab = pd.crosstab(s["mois"], s["manquante"])
        v_mois = stats.contingency.association(tab, method="cramer") if tab.shape[1] == 2 else 0.0
        jv = s[s["jour_valide"]]
        jours = jv.drop_duplicates("date")
        par_saison = jours["date"].dt.month.map(SAISONS).value_counts().reindex(
            ["hiver", "printemps", "ete", "automne"], fill_value=0)
        par_mois = s.groupby("mois")["manquante"].mean()
        taux_ep = s.loc[s["episode"], "manquante"].mean()
        taux_hors = s.loc[~s["episode"], "manquante"].mean()
        mes = s[~s["manquante"]].dropna(subset=["pm25_reseau"])
        rho = stats.spearmanr(mes["pm25_mean"], mes["pm25_reseau"])[0] if len(mes) > 100 else np.nan
        lignes.append({
            "station_id": sid, "station_name": nom,
            "part_manquante_annee": s["manquante"].mean(),
            "part_manquante": jv["manquante"].mean(),
            "part_sous_seuil": jv["sous_seuil"].mean(),
            "part_imputee": jv["manquante"].mean() + jv["sous_seuil"].mean(),
            "mois_le_plus_troue": int(par_mois.idxmax()),
            "part_manquante_ce_mois": par_mois.max(),
            "v_cramer_mois": v_mois,
            **{f"jours_valides_{k}": int(v) for k, v in par_saison.items()},
            "saison_la_moins_couverte": par_saison.idxmin(),
            "rapport_trous_episodes": taux_ep / taux_hors if taux_hors > 0 else np.nan,
            "spearman_reseau": rho,
        })
    d = pd.DataFrame(lignes)

    raisons = {
        "imputee_>30%": d["part_imputee"] > PLAFOND_IMPUTE,
        "sous_seuil_>50%": d["part_sous_seuil"] > PLAFOND_SOUS_SEUIL,
        "saison_peu_couverte": d[[f"jours_valides_{k}" for k in
                                  ["hiver", "printemps", "ete", "automne"]]].min(axis=1) < JOURS_MIN_SAISON,
        "trous_pendant_episodes": d["rapport_trous_episodes"] > RAPPORT_EPISODES,
        "suit_mal_le_reseau": d["spearman_reseau"] < CORR_MIN,
    }
    d["signalements"] = [", ".join(k for k, m in raisons.items() if m.iloc[i]) for i in range(len(d))]
    # écart de l'analyse principale : critères qui touchent directement le niveau de la station
    d["a_ecarter"] = (raisons["sous_seuil_>50%"] | raisons["suit_mal_le_reseau"]
                      | raisons["saison_peu_couverte"])
    return d, par_mois_tous(g)


def par_mois_tous(g: pd.DataFrame) -> pd.DataFrame:
    return g.pivot_table(index="station_id", columns="mois", values="manquante", aggfunc="mean")


def figure(d: pd.DataFrame, mois: pd.DataFrame, chemin):
    d = d.sort_values("part_imputee", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 11), gridspec_kw={"width_ratios": [1, 1.3]})
    y = np.arange(len(d))
    ax = axes[0]
    ax.barh(y, d["part_manquante"], color="#2b6cb0", label="manquante")
    ax.barh(y, d["part_sous_seuil"], left=d["part_manquante"], color="#d69e2e", label="sous le seuil")
    ax.axvline(PLAFOND_IMPUTE, color="#c53030", lw=1, ls="--", label=f"plafond {PLAFOND_IMPUTE:.0%}")
    ax.set_yticks(y, [f"{i} {'*' if e else ''}" for i, e in zip(d["station_id"], d["a_ecarter"])],
                  fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("part des créneaux des jours valides", fontsize=8)
    ax.set_title("Part imputée par station (* = à écarter)", fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    m = mois.loc[d["station_id"]]
    im = ax.imshow(m.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(y, d["station_id"], fontsize=6)
    ax.set_xticks(range(12), ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"], fontsize=8)
    ax.set_title("Part de créneaux manquants par mois", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    g = pd.read_parquet(DATA / "etape4_pm25_30min_impute.parquet",
                        columns=["station_id", "station_name", "period_start", "pm25_mean",
                                 "pm25_reseau", "pm25_statut"])
    d, mois = diagnostiquer(g)
    annee = pd.read_csv(DATA / "etape4_pm25_agrege.csv").query("type_periode == 'annee'")
    d = d.merge(annee[["station_id", "pm25_moyenne", "n_jours_valides"]], on="station_id")
    d = d.sort_values("part_imputee", ascending=False)
    d.to_csv(DATA / "analyse_imputation_stations.csv", index=False)
    figure(d, mois, FIGURES / "analyse_imputation.png")

    pd.set_option("display.width", 200)
    print(f"Stations : {len(d)}  ·  à écarter de l'analyse principale : {d['a_ecarter'].sum()}")
    for k in ["imputee_>30%", "sous_seuil_>50%", "saison_peu_couverte", "trous_pendant_episodes",
              "suit_mal_le_reseau"]:
        print(f"  {k:24s} {d['signalements'].str.contains(k, regex=False).sum()}")
    cols = ["station_id", "station_name", "part_manquante", "part_sous_seuil", "part_imputee",
            "spearman_reseau", "saison_la_moins_couverte", "pm25_moyenne", "signalements"]
    print(d.loc[d["a_ecarter"], cols].round(2).to_string(index=False))
    print("\nAutres stations signalées :")
    print(d.loc[~d["a_ecarter"] & (d["signalements"] != ""), cols].round(2).to_string(index=False))
