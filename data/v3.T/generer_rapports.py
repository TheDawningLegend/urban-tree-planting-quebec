"""Générer les rapports PDF V3 et préversion V4 à partir de leurs résultats."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


V3 = Path(__file__).resolve().parent
ROOT = V3.parents[1]
FIGURES = ROOT / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "data" / "pm25" / "mpl-cache"))
sys.path.insert(0, str(V3.with_name("v2.2T")))

from generer_rapport_v2 import INK, LINE, MUTED, PALE, TEAL, Page, number
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure


class ReportPage(Page):
    def __init__(self, version, index, total, title, subtitle):
        self.figure = Figure(figsize=(8.27, 11.69), facecolor="white")
        self.renderer = RendererAgg(int(self.figure.bbox.width), int(self.figure.bbox.height), self.figure.dpi)
        self.axes = self.figure.add_axes((0, 0, 1, 1), xlim=(0, 100), ylim=(100, 0))
        self.axes.axis("off")
        self.rect(0, 0, 100, 16, INK)
        self.text(8, 3.2, "VILLE DE QUÉBEC   /   PM2,5 2025", 10, "#addcce", True)
        self.text(8, 6.2, title, 26, "white", True)
        self.text(8, 11.8, subtitle, 11, "#d9ebe8")
        self.axes.plot([8, 92], [95, 95], color=LINE, lw=0.8)
        self.text(8, 96.2, f"CARTE V{version}  ·  DOSSIER v{version}.T", 8, MUTED)
        self.text(92, 96.2, f"{index} / {total}", 8, MUTED, align="right")
        self.y = 19.3


def source_links(page, stats, keys):
    for key in keys:
        source = stats["sources"][key]
        license_note = f"  ·  {source['license']}" if source.get("license") else ""
        page.line(source["name"] + license_note, TEAL, source["url"])


def industry_scores(page, rows):
    page.rect(8, page.y, 84, 3.3, PALE)
    for x, label in ((10, "Classification évaluée"), (58, "Précision"), (73, "Rappel"), (87, "F1")):
        page.text(x, page.y + 0.8, label, 9, TEAL, True, align="left" if x == 10 else "right")
    page.y += 4.0
    for label, precision, recall, f1 in rows:
        page.text(10, page.y, label, 9.3)
        page.text(58, page.y, number(100 * precision, 1) + " %", 9.3, align="right")
        page.text(73, page.y, number(100 * recall, 1) + " %", 9.3, align="right")
        page.text(87, page.y, number(f1, 3), 9.3, align="right")
        page.y += 2.4
    page.y += 1.0


def industry_page(pdf, stats):
    model = stats["industrie_v3"]
    evaluation = model["evaluation"]
    cartography = model["cartographie"]
    planning_features = len(model["variables_affectations"])
    baseline_features = len(model["variables"]) - planning_features
    index = model["classes"].index("industriel")
    baseline = evaluation["reference_v2"]["par_classe"]["industriel"]
    updated = evaluation["modele_v3"]["par_classe"]["industriel"]
    page = ReportPage(3, 1, 2, "Identifier les zones industrielles", "Classification supervisée et données municipales")
    page.metric_row([(evaluation["n_test"], "parcelles de test"),
                     (updated["support"], "parcelles industrielles de test"),
                     (evaluation["bloc_m"], "m par bloc géographique")])
    page.section("Une référence municipale par parcelle")
    page.paragraph(f"La Ville de Québec publie l’Utilisation du sol sur Données Québec. Le code I indique l’usage industriel répertorié et sert de référence à l’entraînement. Le fichier recense {number(cartography['industrielles_confirmees'])} parcelles I. La couche de comparaison affiche {number(cartography['contours_industriels_exportes'])} contours exportés.")
    page.paragraph(f"Extra Trees reprend {number(baseline_features)} variables de géométrie, de bâti et de voirie. Les {number(planning_features)} variables ajoutées décrivent le voisinage d’affectations industrialo-commerciales ou portuaires planifiées. Le U-Net de main apprend sur des images étiquetées. La V3 apprend sur les parcelles.")
    page.section("Comparaison sur des secteurs géographiques tenus à l’écart")
    page.paragraph("Des blocs entiers sont réservés au test. La précision mesure la part des prédictions industrielles qui correspondent au code municipal I. Le rappel mesure la part des parcelles de code I retrouvées. Le F1 combine les deux.")
    industry_scores(page, [(label, row["precision"], row["recall"], row["f1-score"])
                           for label, row in (("Référence V2", baseline), ("Modèle V3", updated))])
    detections = []
    for version in ("reference_v2", "modele_v3"):
        confusion = evaluation[version]["confusion"]
        correct = confusion[index][index]
        detections.append((correct, sum(row[index] for row in confusion) - correct))
    (previous_hits, previous_errors), (new_hits, new_errors) = detections
    page.paragraph(f"Sur ce test, la V3 retrouve {number(new_hits)} parcelles I contre {number(previous_hits)} pour la V2 et produit {number(new_errors)} faux positifs contre {number(previous_errors)}. Ces scores précèdent l’utilisation des contours industriels municipaux sur la carte.")
    page.section("De l’usage industriel à la valeur PM2,5")
    industrial_stations = stats["anchors_by_use"].get("industriel", 0)
    if industrial_stations:
        page.paragraph(f"Cette édition compte {number(industrial_stations)} capteurs industriels retenus. Le découpage des zones compatibles place les limites à mi-distance des capteurs.")
    else:
        page.paragraph("Cette édition compte zéro capteur industriel retenu. Les parcelles industrielles restent visibles sur la carte et leur valeur PM2,5 demeure manquante.")
    planning_size_mb = model["sources"]["affectations"]["octets"] / 1_000_000
    page.line(f"Archive municipale des grandes affectations · {number(planning_size_mb, 2)} Mo")
    source_links(page, stats, ("usages", "affectations", "batiments"))
    page.save(pdf)


def road_page(pdf, stats):
    roads = stats["routes_v3"]
    page = ReportPage(3, 2, 2, "Estimer les petites routes", "Une moyenne à parts égales des deux sources")
    page.metric_row([(roads["estimated_local_components"], "composantes locales estimées"),
                     (roads["measured_road_stations"], "capteurs routiers retenus"),
                     (roads["quartiers_with_non_road_observations"], "quartiers avec mesure hors route")])
    page.section("Deux moyennes pour chaque voie locale")
    page.paragraph("Le calcul vise les composantes sans valeur classées uniquement locales par la Ville, dont les voies principales, secondaires et tertiaires.")
    page.paragraph(f"Pour la voirie, seuls les tronçons voisins avec une référence de capteur contribuent. Une jonction exige une extrémité à {number(roads['road_contact_tolerance_m'])} m ou moins de l’autre route. Chaque capteur routier compte une fois.")
    page.paragraph(f"Pour les quartiers officiels à {number(roads['quartier_proximity_m'])} m ou moins de la voie, le calcul prend la moyenne des capteurs hors route conservés. Chaque quartier renseigné compte une fois.")
    page.rect(8, page.y, 84, 6.4, PALE)
    page.text(50, page.y + 1.5, "PM2,5 = 0,5 × moyenne des routes + 0,5 × moyenne des quartiers",
              10.2, TEAL, True, align="center")
    page.y += 8.4
    page.paragraph(f"Il faut les deux groupes pour publier une estimation. Sur {number(roads['eligible_local_components'])} composantes admissibles, {number(roads['missing_road_only'])} manquent seulement de référence routière, {number(roads['missing_quartier_only'])} seulement de référence de quartier et {number(roads['missing_both'])} des deux.")
    page.section("Provenance et contrôle des capteurs")
    page.paragraph(f"Entrée PM2,5 de cette édition · {stats['source']}. La carte et le GeoJSON donnent les valeurs en µg/m³ et leur provenance.")
    if "carte_capteurs.html" in stats["source"]:
        page.paragraph("L’édition reprend les exclusions historiques. Vérifier les maxima et une éventuelle défaillance liée aux insectes requiert les séries détaillées.")
    page.paragraph("Dans le traitement R, l’humidité moyenne est une covariable. Le seuil météorologique de 80 % sert à compter les heures humides.")
    source_links(page, stats, ("pm25", "voirie", "quartiers"))
    page.save(pdf)


def refinement_page(pdf, stats):
    results = stats["raffinement_v4"]
    counts = results["entites_par_raffinement"]
    page = ReportPage(4, 1, 1, "Raffiner les sous-zones", "Préversion V4 · dérivée de l’export PM2,5 V3")
    page.metric_row([(results["sous_zones_v3"], "sous-zones V3"),
                     (results["sous_zones_v3_raffinees"], "sous-zones V3 affinées"),
                     (results["secteurs_melanges"], "secteurs à deux valeurs")])
    page.section("Un seuil calculé sur les capteurs de Limoilou")
    observed = results["max_plus_proche_capteur_limoilou_m"]
    if observed is not None:
        page.paragraph(f"Dans Vieux-Limoilou, Lairet et Maizerets, le plus grand écart au capteur le plus proche est de {number(observed, 1)} m sur {number(results['capteurs_limoilou_positions_distinctes'])} positions. Le réglage automatique prend le multiple de 100 m strictement supérieur, avec un plancher de 500 m.")
    else:
        page.paragraph("L’écart entre capteurs de Limoilou demande au moins deux positions conservées distinctes. Le réglage automatique part de 500 m lorsque cet écart est indisponible.")
    page.paragraph(f"Un rayon de {number(results['distance_protection_m'])} m protège les {number(results['capteurs_conserves'])} capteurs retenus. Les quartiers de Limoilou sont exclus du mélange. {number(counts.get('mesure_conservee', 0))} entités portent la mesure du capteur qui leur est associé.")
    page.section("Des bandes aux limites des sous-zones éloignées")
    page.paragraph(f"Le découpage vise les zones éloignées sans appui local et les bordures au-delà du rayon de protection d’une mesure locale. Sur les sous-zones V3 affinées, {number(results['sous_zones_locales_raffinees'])} ont un appui local conservé près du capteur.")
    page.paragraph(f"Les bandes suivent les limites de sous-zones V3 voisines sur une largeur maximale de {number(results['largeur_bande_m'])} m. Si deux bandes se chevauchent, la plus longue limite commune est prioritaire.")
    page.rect(8, page.y, 84, 6.4, PALE)
    page.text(50, page.y + 1.5, "PM2,5 du secteur = 0,5 × PM2,5 V3 locale + 0,5 × PM2,5 V3 voisine",
              10.2, TEAL, True, align="center")
    page.y += 8.4
    page.paragraph(f"Chaque mélange repart des valeurs V3. Dans le périmètre du raffinement, {number(results['sous_zones_avec_industrie_voisine_sans_pm'])} sous-zones signalent une voisine industrielle sans valeur. Il faut deux valeurs pour établir un mélange.")
    page.section("Comparer les deux versions sur la carte")
    page.paragraph(f"La carte compare {number(results['entites_v4'])} entités V4 aux sous-zones initiales. Le GeoJSON conserve les identifiants et les valeurs V3 du parent et de la voisine pour les secteurs mélangés et permet de futures jointures avec la canopée.")
    page.line("py -3.9 data/v4.T/generer_carte_v4.py", TEAL)
    page.save(pdf)


def render(version, stats, pages):
    output = FIGURES / f"rapport_pm25_quebec_v{version}.pdf"
    with TemporaryDirectory(dir=FIGURES) as directory:
        temporary = Path(directory) / output.name
        with PdfPages(temporary, metadata={"Title": f"PM2,5 à Québec · Carte V{version}"}) as pdf:
            for page in pages:
                page(pdf, stats)
        temporary.replace(output)
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=(3, 4), type=int, help="générer un seul rapport")
    args = parser.parse_args()
    page_groups = {3: (industry_page, road_page), 4: (refinement_page,)}
    selected = [args.version] if args.version else page_groups.keys()
    stats = {version: json.loads((V3.with_name(f"v{version}.T") / f"resultats_v{version}.json")
                                 .read_text(encoding="utf-8")) for version in selected}
    for version in selected:
        render(version, stats[version], page_groups[version])


if __name__ == "__main__":
    main()
