"""QQ-plots de PM2.5 pour choisir une loi en vue de l'imputation multiple.

Entrée : Code/data/etape2_pm25_30min_nettoye.parquet (sortie de download_pm2.5.py)
Sorties : Code/figures/qq_reseau.png, Code/figures/qq_stations.png
Prérequis : pip install pandas pyarrow scipy matplotlib

Étape 3 (etape3_filtrer_stations, importée de download_pm25.py) appliquée avant :
  - on exclut les capteurs dont plus de la moitié des valeurs sont des zéros exacts
    (médiane nulle : capteur défaillant ou qui plafonne à 0, ex. 212) ;
  - on exclut les stations couvertes à moins de 50 % de l'année.
Les vrais extrêmes (feux, chauffage au bois, smog) sont conservés ; seules les erreurs
ont été retirées à l'étape 2.

Les valeurs nulles n'ont pas de logarithme. Elles sont exclues des QQ-plots et leur
proportion est indiquée sur chaque graphique. Le 4e panneau du réseau montre
PM2.5 / médiane du réseau au même instant, ce qui neutralise les épisodes régionaux.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.interpolate import LSQUnivariateSpline

from download_pm25 import etape3_filtrer_stations, ZERO_MAX, COUVERTURE_MIN

CODE = Path(__file__).resolve().parents[2]   # src/pm25_cleaning/ -> Code/
ENTREE = CODE / "data" / "etape2_pm25_30min_nettoye.parquet"
FIGURES = CODE / "figures"
N_POINTS = 5000          # points tracés par QQ-plot (quantiles régulièrement espacés)
GRAINE = 0
NB_NOEUDS = 6           # nœuds intérieurs de la spline


def quantiles_empiriques(x: np.ndarray, n: int = N_POINTS):
    """Probabilités et quantiles empiriques régulièrement espacés."""
    p = (np.arange(1, n + 1) - 0.5) / n
    return p, np.quantile(x, p)


def tracer_spline(ax, x, y, log=False):
    """Spline cubique de régression (NB_NOEUDS nœuds intérieurs placés aux quantiles de x)
    ajustée aux points du QQ-plot, pour visualiser la tendance des écarts."""
    if log:
        x, y = np.log(x), np.log(y)
    garde = np.concatenate([[True], np.diff(x) > 0])   # x strictement croissant
    x, y = x[garde], y[garde]
    noeuds = np.quantile(x, np.linspace(0, 1, NB_NOEUDS + 2)[1:-1])
    spl = LSQUnivariateSpline(x, y, noeuds, k=3)
    xs = np.linspace(x.min(), x.max(), 400)
    ys = spl(xs)
    if log:
        xs, ys = np.exp(xs), np.exp(ys)
    ax.plot(xs, ys, "-", color="#d69e2e", lw=2, label="spline lissée")


def r2_qq(theo, emp):
    """Coefficient de corrélation au carré du QQ-plot (1 = ajustement parfait)."""
    return np.corrcoef(theo, emp)[0, 1] ** 2


def qq_lognormale(ax, x, titre, part_zero):
    lx = np.log(x)
    p, q = quantiles_empiriques(lx)
    mu, sigma = lx.mean(), lx.std()
    theo = stats.norm.ppf(p, mu, sigma)
    ax.plot(theo, q, ".", ms=2, color="#2b6cb0")
    lim = [min(theo.min(), q.min()), max(theo.max(), q.max())]
    ax.plot(lim, lim, "-", color="#c53030", lw=1, label="droite y = x")
    tracer_spline(ax, theo, q)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"{titre}\nzéros : {part_zero:.0%}  ·  R² = {r2_qq(theo, q):.3f}", fontsize=9)
    ax.set_xlabel("quantiles théoriques, loi normale", fontsize=8)
    ax.set_ylabel("quantiles de log(PM2.5)", fontsize=8)
    ax.tick_params(labelsize=7)


def qq_gamma(ax, x, titre):
    rng = np.random.default_rng(GRAINE)
    ech = rng.choice(x, size=min(len(x), 200_000), replace=False)
    a, loc, scale = stats.gamma.fit(ech, floc=0)
    p, q = quantiles_empiriques(x)
    theo = stats.gamma.ppf(p, a, loc, scale)
    ax.loglog(theo, q, ".", ms=2, color="#2f855a")
    lim = [min(theo.min(), q.min()), max(theo.max(), q.max())]
    ax.loglog(lim, lim, "-", color="#c53030", lw=1, label="droite y = x")
    tracer_spline(ax, theo, q, log=True)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"{titre}\nforme = {a:.2f}  ·  R² (log) = {r2_qq(np.log(theo), np.log(q)):.3f}",
                 fontsize=9)
    ax.set_xlabel("quantiles théoriques, loi gamma", fontsize=8)
    ax.set_ylabel("quantiles de PM2.5 (µg/m³)", fontsize=8)
    ax.tick_params(labelsize=7)


def stations_representatives(df: pd.DataFrame, k: int = 6) -> list[int]:
    """Stations avec beaucoup de données, réparties selon leur proportion de zéros."""
    resume = df.groupby("station_id")["pm25_mean"].agg(
        n="count", zero=lambda s: (s == 0).mean())
    resume = resume.sort_values("zero")
    rangs = np.linspace(0, len(resume) - 1, k).round().astype(int)
    return resume.index[rangs].tolist()


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    df = pd.read_parquet(ENTREE, columns=["station_id", "station_name", "period_start",
                                          "sample_count", "pm25_mean", "hum_mean", "temp_mean"])
    df, resume = etape3_filtrer_stations(df)
    print(f"Stations retenues : {resume['retenue'].sum()} / {len(resume)}")
    print(resume.loc[~resume["retenue"], "raison_exclusion"].value_counts().to_string())
    pm = df["pm25_mean"].dropna()
    pos = pm[pm > 0].to_numpy()
    part_zero = (pm == 0).mean()
    print(f"Valeurs : {len(pm):,}  ·  zéros : {part_zero:.1%}  ·  positives : {len(pos):,}")

    # 1) Réseau entier : log-normale vs gamma, et histogramme de log10
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    axes = axes.flat
    qq_lognormale(axes[0], pos, "Réseau : log-normale (valeurs > 0)", part_zero)
    qq_gamma(axes[1], pos, "Réseau : gamma (valeurs > 0)")
    axes[2].hist(np.log10(pos), bins=120, color="#718096")
    axes[2].set_title(f"Histogramme de log10(PM2.5 > 0)\n+ {part_zero:.0%} de zéros exacts non tracés",
                      fontsize=9)
    axes[2].set_xlabel("log10(µg/m³)", fontsize=8)
    axes[2].tick_params(labelsize=7)
    # médiane plancher à 1 µg/m³ : évite des ratios énormes quand le réseau est presque à 0
    ratio = (df["pm25_mean"] / df["pm25_reseau"].clip(lower=1)).to_numpy()
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    qq_lognormale(axes[3], ratio, "Réseau : PM2.5 / max(médiane du réseau, 1) (> 0)",
                  (df["pm25_mean"] == 0).mean())
    axes[3].set_ylabel("quantiles de log(PM2.5 / médiane réseau)", fontsize=8)
    fig.suptitle(f"{resume['retenue'].sum()} stations retenues sur {len(resume)} "
                 f"(zéros ≤ {ZERO_MAX:.0%}, couverture ≥ {COUVERTURE_MIN:.0%})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / "qq_reseau.png", dpi=150)

    # 2) Petits multiples : stations représentatives
    ids = stations_representatives(df)
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, sid in zip(axes.flat, ids):
        s = df.loc[df["station_id"] == sid]
        v = s["pm25_mean"].dropna()
        nom = s["station_name"].iloc[0][:38]
        qq_lognormale(ax, v[v > 0].to_numpy(), f"{sid} · {nom}", (v == 0).mean())
    fig.tight_layout()
    fig.savefig(FIGURES / "qq_stations.png", dpi=150)
    print(f"Stations tracées : {ids}")
    print(f"Figures écrites dans {FIGURES}")
