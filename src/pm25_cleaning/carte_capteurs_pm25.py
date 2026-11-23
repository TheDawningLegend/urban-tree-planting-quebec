"""Carte des capteurs PM2.5 à Québec, étape par étape, et repérage des capteurs redondants.

La carte a un sélecteur d'étape : 1. données brutes, 2. nettoyage, 3. filtrage des
stations, 4. imputation et agrégation, 5. diagnostic et redondance.

Entrées :
  revolvair_30min_mean_2025/stations_with_data.csv   (coordonnées des 106 stations)
  Code/data/etape3_stations.csv, etape4_pm25_30min_impute.parquet, etape4_pm25_agrege.csv
  Code/data/analyse_imputation_stations.csv          (produit par analyse_imputation_pm25.py)
Sorties :
  Code/figures/carte_capteurs.html        (carte interactive, s'ouvre dans un navigateur)
  Code/data/correlations_capteurs.csv     (une ligne par paire de stations retenues)
  Code/data/capteurs_redondants.csv       (paires redondantes et station à retirer)
  Code/data/stations_par_etape.csv        (indicateurs de chaque station à chaque étape)
Prérequis : pip install pandas pyarrow numpy

Corrélation plutôt que covariance : la covariance dépend du niveau de pollution de chaque
station (une station plus polluée a mécaniquement une covariance plus forte). La
corrélation, entre -1 et 1, compare seulement la façon dont deux capteurs varient ensemble.

Deux corrélations par paire, sur les moyennes journalières mesurées (log(1 + PM2.5),
jours avec au moins 75 % de créneaux mesurés, au moins 60 jours en commun) :
  - r_brut  : inclut les épisodes régionaux, qui font varier toutes les stations ensemble ;
              elle est donc presque toujours élevée et peu informative ;
  - r_local : après soustraction de la médiane du réseau ; elle mesure si deux capteurs
              portent la même information locale. C'est celle qui compte pour la redondance.
Paire redondante : r_local ≥ R_LOCAL_MIN et distance ≤ DISTANCE_MAX_KM. La distance est
indispensable : les stations officielles ont entre elles un r_local d'environ 0,9 même à
15 km, parce que leur instrument réagit autrement que les capteurs citoyens qui forment
la médiane du réseau (r_local mesure alors le type d'appareil, pas le lieu). On retire la station
qui a le moins de jours valides (à égalité, celle qui a le plus de signalements).
"""
import json
import numpy as np
import pandas as pd

from download_pm25 import DATA, CODE, RACINE, PART_MIN_JOUR, etape1_charger, etape2_nettoyer

FIGURES = CODE / "figures"
R_LOCAL_MIN = 0.90
DISTANCE_MAX_KM = 2.0      # les stations officielles d'un même site ont parfois des coordonnées décalées (~1,5 km)
JOURS_COMMUNS_MIN = 60


def distance_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def moyennes_journalieres_mesurees(g: pd.DataFrame) -> pd.DataFrame:
    m = g[g["pm25_statut"].isin(["observee", "sous_seuil"])].copy()
    m["date"] = m["period_start"].dt.normalize()
    d = m.groupby(["station_id", "date"]).agg(
        pm25=("pm25_mean", "mean"), n=("pm25_mean", "size"), reseau=("pm25_reseau", "median"))
    creneaux = g.groupby("station_id")["creneaux_jour"].first()
    d = d.reset_index()
    d = d[d["n"] >= PART_MIN_JOUR * d["station_id"].map(creneaux)]
    d["log_pm25"] = np.log1p(d["pm25"])
    d["local"] = d["log_pm25"] - np.log1p(d["reseau"])
    return d


def correlations(d: pd.DataFrame, coords: pd.DataFrame) -> pd.DataFrame:
    brut = d.pivot(index="date", columns="station_id", values="log_pm25")
    local = d.pivot(index="date", columns="station_id", values="local")
    cb = brut.corr(min_periods=JOURS_COMMUNS_MIN)
    cl = local.corr(min_periods=JOURS_COMMUNS_MIN)
    n = brut.notna().astype(int)
    communs = n.T @ n
    ids = cb.index.to_numpy()
    i, j = np.triu_indices(len(ids), 1)
    p = pd.DataFrame({"station_a": ids[i], "station_b": ids[j], "r_brut": cb.to_numpy()[i, j],
                      "r_local": cl.to_numpy()[i, j], "jours_communs": communs.to_numpy()[i, j]})
    p = p.dropna(subset=["r_brut"])
    ca, cb_ = coords.loc[p["station_a"]], coords.loc[p["station_b"]]
    p["distance_km"] = distance_km(ca["lat"].to_numpy(), ca["long"].to_numpy(),
                                   cb_["lat"].to_numpy(), cb_["long"].to_numpy())
    return p.reset_index(drop=True)


def redondances(p: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    r = p[(p["r_local"] >= R_LOCAL_MIN) & (p["distance_km"] <= DISTANCE_MAX_KM)].copy()

    def a_retirer(row):
        a, b = info.loc[row["station_a"]], info.loc[row["station_b"]]
        cle_a = (a["n_jours_valides"], -a["n_signalements"])
        cle_b = (b["n_jours_valides"], -b["n_signalements"])
        return row["station_b"] if cle_a >= cle_b else row["station_a"]

    r["station_a_retirer"] = r.apply(a_retirer, axis=1).astype(int) if len(r) else []
    return r.sort_values("r_local", ascending=False)


ETAPES = [
    ("brut", "1. Données brutes",
     "Les 106 stations telles qu'exportées par RevolvAir. Couleur : moyenne brute de PM2.5 "
     "(zéros compris). Aucune correction."),
    ("nettoyage", "2. Nettoyage",
     "Valeurs aberrantes mises à NaN : hors bornes (< 0 ou > 500), QC invalide, moins de "
     "3 mesures dans la fenêtre, pics isolés. Aucune ligne supprimée."),
    ("filtrage", "3. Filtrage des stations",
     "Stations retirées (en gris) : plus de 50 % de zéros ou moins de 50 % de l'année couverte."),
    ("imputation", "4. Imputation et agrégation",
     "Tobit sur le log, 10 jeux imputés. Couleur : moyenne annuelle des jours valides "
     "(≥ 75 % de créneaux mesurés)."),
    ("diagnostic", "5. Diagnostic et redondance",
     "Contour rouge : station à écarter (sous le seuil > 50 %, saison avec < 45 jours valides "
     "ou corrélation avec le réseau < 0,6). Pointillés : paires redondantes ; croix : station "
     "redondante à retirer."),
]


def indicateurs_par_etape(df1: pd.DataFrame, df2: pd.DataFrame, comptes2: pd.DataFrame,
                          etape3: pd.DataFrame, annee: pd.DataFrame, diag: pd.DataFrame,
                          a_retirer: set) -> pd.DataFrame:
    """Une ligne par station, avec les indicateurs de chaque étape."""
    g1 = df1.groupby("station_id")["pm25_mean"]
    g2 = df2.groupby("station_id")["pm25_mean"]
    t = pd.DataFrame({
        "brut_moyenne": g1.mean(), "brut_n": g1.count(),
        "brut_part_zeros": g1.apply(lambda s: (s == 0).mean()),
        "nettoyage_moyenne": g2.mean(), "nettoyage_n": g2.count(),
    })
    t = t.join(comptes2.set_index("station_id")[["total_retire"]].rename(
        columns={"total_retire": "nettoyage_retirees"}))
    t = t.join(etape3.set_index("station_id")[["retenue", "raison_exclusion", "couverture"]])
    t["filtrage_moyenne"] = t["nettoyage_moyenne"].where(t["retenue"])
    t = t.join(annee.set_index("station_id")[["pm25_moyenne", "n_jours_valides", "part_imputee"]]
               .rename(columns={"pm25_moyenne": "imputation_moyenne"}))
    t = t.join(diag.set_index("station_id")[["part_sous_seuil", "spearman_reseau",
                                             "signalements", "a_ecarter"]])
    t["redondante_a_retirer"] = t.index.isin(a_retirer)
    t["diagnostic_moyenne"] = t["imputation_moyenne"]
    return t.reset_index()


def carte_html(stations: pd.DataFrame, liens: pd.DataFrame, chemin):
    """Carte Leaflet autonome avec un sélecteur d'étape (fonds Esri chargés par le navigateur)."""
    vmin, vmax = stations["imputation_moyenne"].quantile([0.05, 0.95])
    donnees = stations.replace({np.nan: None}).to_dict(orient="records")
    lignes = liens.replace({np.nan: None}).to_dict(orient="records")
    etapes = [{"cle": k, "titre": t, "texte": x} for k, t, x in ETAPES]
    gabarit = GABARIT_HTML
    for cle, val in {"__STATIONS__": json.dumps(donnees, ensure_ascii=False),
                     "__LIENS__": json.dumps(lignes, ensure_ascii=False),
                     "__ETAPES__": json.dumps(etapes, ensure_ascii=False),
                     "__VMIN__": f"{vmin:.2f}", "__VMAX__": f"{vmax:.2f}"}.items():
        gabarit = gabarit.replace(cle, val)
    chemin.write_text(gabarit, encoding="utf-8")


GABARIT_HTML = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Capteurs PM2.5 Québec</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #carte { height: 100%; margin: 0; font-family: system-ui, sans-serif; }
  .boite { background: white; padding: 8px 10px; border-radius: 6px; font-size: 12px;
           line-height: 1.5; box-shadow: 0 1px 4px rgba(0,0,0,.3); max-width: 300px; }
  .boite h3 { margin: 0 0 4px; font-size: 13px; }
  .etape { display: block; width: 100%; text-align: left; margin: 2px 0; padding: 4px 6px;
           border: 1px solid #ccc; border-radius: 4px; background: #f7f7f7; cursor: pointer; font-size: 12px; }
  .etape.active { background: #2b6cb0; color: white; border-color: #2b6cb0; }
  .degrade { height: 10px; width: 160px; background: linear-gradient(90deg,#fff5b8,#f5a623,#c0392b,#5b1a3a); }
  .pastille { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:4px; vertical-align:middle; }
  table.hist { border-collapse: collapse; margin-top: 4px; }
  table.hist td { padding: 0 6px 0 0; }
</style></head><body><div id="carte"></div>
<script>
const stations = __STATIONS__;
const liens = __LIENS__;
const ETAPES = __ETAPES__;
const VMIN = __VMIN__, VMAX = __VMAX__;
const carte = L.map('carte').setView([46.825, -71.24], 13);
const fonds = {
  'Esri – rues': L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',
    {maxZoom: 19, attribution: 'Tuiles &copy; Esri'}),
  'Esri – gris clair': L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}',
    {maxZoom: 16, attribution: 'Tuiles &copy; Esri'}),
  'Esri – satellite': L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    {maxZoom: 19, attribution: 'Tuiles &copy; Esri'}),
  'OpenStreetMap (serveur web seulement)': L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
    {maxZoom: 19, attribution: '&copy; contributeurs OpenStreetMap'}),
};
fonds['Esri – rues'].addTo(carte);
L.control.layers(fonds, null, {collapsed: true}).addTo(carte);

function couleur(v) {
  if (v === null || v === undefined) return '#c8c8c8';
  const t = Math.max(0, Math.min(1, (v - VMIN) / (VMAX - VMIN)));
  const pal = [[255,245,184],[245,166,35],[192,57,43],[91,26,58]];
  const k = Math.min(2, Math.floor(t * 3)), f = t * 3 - k;
  const c = pal[k].map((x, i) => Math.round(x + f * (pal[k+1][i] - x)));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
const v = (x, d=2) => (x === null || x === undefined) ? '—' : Number(x).toFixed(d);
const pct = x => (x === null || x === undefined) ? '—' : Math.round(x * 100) + ' %';

const couche = L.layerGroup().addTo(carte);
const pos = {};
for (const s of stations) pos[s.station_id] = [s.lat, s.long];

function popup(s, etape) {
  let h = `<b>${s.station_id} · ${s.name}</b><br>`;
  if (etape === 'brut') h += `Mesures : ${s.brut_n ?? 0} · zéros : ${pct(s.brut_part_zeros)}<br>`;
  if (etape === 'nettoyage') h += `Valeurs retirées : ${s.nettoyage_retirees ?? 0}<br>`;
  if (etape === 'filtrage') h += s.retenue ? `Retenue · couverture ${pct(s.couverture)}<br>`
                                           : `<b>Exclue</b> : ${s.raison_exclusion} · couverture ${pct(s.couverture)}<br>`;
  if (etape === 'imputation' && s.retenue) h += `Jours valides : ${s.n_jours_valides} · part imputée : ${pct(s.part_imputee)}<br>`;
  if (etape === 'diagnostic' && s.retenue) {
    h += `Sous le seuil : ${pct(s.part_sous_seuil)} · corrélation réseau : ${v(s.spearman_reseau)}<br>`;
    if (s.signalements) h += `Signalements : ${s.signalements}<br>`;
    if (s.redondante_a_retirer) h += `<b>Redondante, à retirer</b><br>`;
  }
  h += `<table class="hist"><tr><td>Brute</td><td>${v(s.brut_moyenne)}</td></tr>` +
       `<tr><td>Nettoyée</td><td>${v(s.nettoyage_moyenne)}</td></tr>` +
       `<tr><td>Imputée (annuelle)</td><td>${v(s.imputation_moyenne)}</td></tr></table>` +
       `<small>moyennes en µg/m³</small>`;
  return h;
}

function afficher(etape) {
  couche.clearLayers();
  const idx = ETAPES.findIndex(e => e.cle === etape);
  for (const s of stations) {
    const exclue = idx >= 2 && !s.retenue;
    const val = s[etape + '_moyenne'];
    let bord = '#333', poids = 1;
    if (etape === 'diagnostic' && s.a_ecarter) { bord = '#d0021b'; poids = 3; }
    const m = L.circleMarker(pos[s.station_id], {radius: exclue ? 5 : 7, color: exclue ? '#888' : bord,
      weight: poids, fillColor: exclue ? '#c8c8c8' : couleur(val), fillOpacity: exclue ? 0.6 : 0.9});
    m.bindPopup(popup(s, etape)).addTo(couche);
    if (etape === 'diagnostic' && s.redondante_a_retirer) {
      L.marker(pos[s.station_id], {icon: L.divIcon({className: '', html:
        '<div style="color:#2b6cb0;font:bold 16px sans-serif;transform:translate(-4px,-10px)">✕</div>'})})
        .bindPopup(popup(s, etape)).addTo(couche);
    }
  }
  if (etape === 'diagnostic') for (const l of liens) {
    L.polyline([pos[l.station_a], pos[l.station_b]], {color: '#2b6cb0', weight: 3, dashArray: '4 4'})
      .bindPopup(`${l.station_a} ↔ ${l.station_b}<br>corrélation locale = ${l.r_local.toFixed(3)}<br>` +
                 `distance = ${(l.distance_km*1000).toFixed(0)} m<br>à retirer : ${l.station_a_retirer}`)
      .addTo(couche);
  }
  document.querySelectorAll('.etape').forEach(b => b.classList.toggle('active', b.dataset.cle === etape));
  const e = ETAPES[idx];
  const actives = stations.filter(s => idx < 2 || s.retenue).length;
  document.getElementById('texte').innerHTML = `<b>${e.titre}</b> · ${actives} stations<br>${e.texte}`;
}

const panneau = L.control({position: 'topleft'});
panneau.onAdd = () => {
  const d = L.DomUtil.create('div', 'boite');
  d.innerHTML = '<h3>Étapes du traitement</h3>' +
    ETAPES.map(e => `<button class="etape" data-cle="${e.cle}">${e.titre}</button>`).join('') +
    '<div id="texte" style="margin-top:6px"></div>';
  L.DomEvent.disableClickPropagation(d);
  d.querySelectorAll('.etape').forEach(b => b.onclick = () => afficher(b.dataset.cle));
  return d;
};
panneau.addTo(carte);

const leg = L.control({position: 'bottomright'});
leg.onAdd = () => { const d = L.DomUtil.create('div', 'boite'); d.innerHTML =
  `<b>PM2.5 moyenne (µg/m³)</b><div class="degrade"></div>` +
  `<div style="display:flex;justify-content:space-between;width:160px"><span>${VMIN.toFixed(1)}</span><span>${VMAX.toFixed(1)}</span></div>` +
  `<span class="pastille" style="background:#c8c8c8"></span>station exclue<br>` +
  `<span class="pastille" style="border:3px solid #d0021b"></span>à écarter (diagnostic)<br>` +
  `<span style="color:#2b6cb0">✕ - - -</span> redondante / paire redondante`; return d; };
leg.addTo(carte);
afficher('brut');
</script></body></html>"""


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    coords = pd.read_csv(RACINE / "revolvair_30min_mean_2025" / "stations_with_data.csv")
    coords = coords.rename(columns={"id": "station_id"})[["station_id", "name", "lat", "long", "source_id"]]

    # Étapes 1 et 2 recalculées (rapide) ; étapes 3 et 4 lues dans Code/data
    df1 = etape1_charger()
    df2, comptes2 = etape2_nettoyer(df1)
    etape3 = pd.read_csv(DATA / "etape3_stations.csv")
    annee = pd.read_csv(DATA / "etape4_pm25_agrege.csv").query("type_periode == 'annee'")
    diag = pd.read_csv(DATA / "analyse_imputation_stations.csv")

    g = pd.read_parquet(DATA / "etape4_pm25_30min_impute.parquet",
                        columns=["station_id", "period_start", "pm25_mean", "pm25_statut",
                                 "pm25_reseau", "creneaux_jour"])
    d = moyennes_journalieres_mesurees(g)
    paires = correlations(d, coords.set_index("station_id"))
    paires.to_csv(DATA / "correlations_capteurs.csv", index=False)
    info = annee.set_index("station_id")[["n_jours_valides"]].join(
        diag.set_index("station_id")["signalements"].fillna(""))
    info["n_signalements"] = info["signalements"].str.count(",") + (info["signalements"] != "")
    red = redondances(paires, info)
    red.to_csv(DATA / "capteurs_redondants.csv", index=False)

    st = coords.merge(indicateurs_par_etape(df1, df2, comptes2, etape3, annee, diag,
                                            set(red["station_a_retirer"])),
                      on="station_id", how="left")
    st["retenue"] = st["retenue"].fillna(False).astype(bool)
    st["a_ecarter"] = st["a_ecarter"].fillna(False).astype(bool)
    st["signalements"] = st["signalements"].fillna("")
    st.drop(columns=["lat", "long", "name", "source_id"]).to_csv(DATA / "stations_par_etape.csv", index=False)
    carte_html(st, red, FIGURES / "carte_capteurs.html")

    print(f"Paires analysées : {len(paires):,}  ·  r_brut médian {paires['r_brut'].median():.2f}  ·  "
          f"r_local médian {paires['r_local'].median():.2f}")
    print(f"Paires redondantes (r_local ≥ {R_LOCAL_MIN}, ≤ {DISTANCE_MAX_KM} km) : {len(red)}")
    print(f"Stations redondantes à retirer : {sorted(set(red['station_a_retirer']))}")
    print(f"Carte : {FIGURES / 'carte_capteurs.html'}")
