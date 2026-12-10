from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "pm25" / "mpl-cache"))

import matplotlib as mpl
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle


mpl.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})

WIDTH = 595
HEIGHT = 842
LEFT = 44
BODY_WIDTH = WIDTH - 2 * LEFT
INK = "#182922"
MUTED = "#4d6258"
GREEN = "#265e48"
PALE = "#eaf3ec"
LINE = "#cbdad1"
BEIGE = "#f6f2e5"


def count(value):
    return f"{value:,}".replace(",", " ") if isinstance(value, int) else str(value)


def decimal(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


class Page:
    def __init__(self, number, label, title, subtitle=None):
        self.figure = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=72)
        self.axes = self.figure.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(HEIGHT, 0))
        self.axes.axis("off")
        self.renderer = RendererAgg(WIDTH, HEIGHT, 72)
        self.rect(LEFT, 41, 28, 4, GREEN)
        self.draw(LEFT + 38, 37, label.upper(), 8.6, GREEN, weight="bold")
        self.draw(LEFT, 59, title, 28, INK, weight="bold")
        self.y = 109
        if subtitle:
            self.paragraph(subtitle, size=10.8, color=MUTED, gap=14)
        self.rect(LEFT, 797, BODY_WIDTH, 0.5, LINE)
        self.draw(LEFT, 810, "VILLE DE QUÉBEC  ·  DONNÉES 2025  ·  BRANCHE RCODE", 8, MUTED)
        self.draw(WIDTH - LEFT, 810, f"{number} / 3", 8, MUTED, align="right")

    def rect(self, x, y, w, h, color):
        self.axes.add_patch(Rectangle((x, y), w, h, linewidth=0, facecolor=color))

    def draw(self, x, y, value, size, color=INK, weight="normal", align="left", url=None, family="DejaVu Sans"):
        self.axes.text(x, y, value, fontsize=size, fontfamily=family, color=color, fontweight=weight,
                       horizontalalignment=align, verticalalignment="top", url=url)

    def wrap(self, content, font, width):
        rows = []
        current = ""
        for word in content.split(" "):
            proposed = f"{current} {word}" if current else word
            actual, _, _ = self.renderer.get_text_width_height_descent(proposed, font, False)
            if actual > width and current:
                rows.append(current)
                current = word
            else:
                current = proposed
        if current:
            rows.append(current)
        return rows

    def paragraph(self, value, size=10.1, color=INK, gap=9, inset=0, width=BODY_WIDTH):
        font = FontProperties(family="DejaVu Sans", size=size)
        rows = self.wrap(value, font, width - inset)
        for row in rows:
            self.draw(LEFT + inset, self.y, row, size, color)
            self.y += size * 1.43
        self.y += gap

    def heading(self, value):
        self.draw(LEFT, self.y, value, 13.1, GREEN, weight="bold")
        self.y += 23

    def callout(self, title, value, fill=PALE):
        font = FontProperties(family="DejaVu Sans", size=9.8)
        rows = self.wrap(value, font, BODY_WIDTH - 25)
        height = 36 + len(rows) * 14
        self.rect(LEFT, self.y, BODY_WIDTH, height, fill)
        self.rect(LEFT, self.y, 3, height, GREEN)
        self.draw(LEFT + 13, self.y + 9, title, 10.5, GREEN, weight="bold")
        for i, row in enumerate(rows):
            self.draw(LEFT + 13, self.y + 28 + i * 14, row, 9.8, INK)
        self.y += height + 13

    def metrics(self, entries):
        width = (BODY_WIDTH - 20) / 3
        for index, (value, label) in enumerate(entries):
            x = LEFT + index * (width + 10)
            self.rect(x, self.y, width, 58, PALE)
            self.draw(x + 10, self.y + 8, value, 18, GREEN, weight="bold")
            self.draw(x + 10, self.y + 35, label, 8.2, MUTED)
        self.y += 72

    def command(self, command):
        self.rect(LEFT, self.y, BODY_WIDTH, 23, PALE)
        self.draw(LEFT + 9, self.y + 6, command, 8.4, INK, family="DejaVu Sans Mono")
        self.y += 31

    def source(self, label, link):
        self.draw(LEFT, self.y, label, 8.45, GREEN, url=link)
        self.y += 15

    def validation_table(self, rows):
        columns = [(LEFT + 9, "left"), (LEFT + 333, "right"),
                   (LEFT + 418, "right"), (WIDTH - LEFT - 9, "right")]
        self.rect(LEFT, self.y, BODY_WIDTH, 20, PALE)
        for (x, align), label in zip(columns, ("Méthode", "MAE", "RMSE", "Biais")):
            self.draw(x, self.y + 5, label, 8.7, GREEN, weight="bold", align=align)
        self.y += 20
        for label, mae, rmse, bias in rows:
            values = [label, decimal(mae, 3), decimal(rmse, 3), decimal(bias, 3)]
            for (x, align), value in zip(columns, values):
                self.draw(x, self.y + 5, value.replace("-", "−"), 8.7, INK, align=align)
            self.rect(LEFT, self.y + 17, BODY_WIDTH, 0.5, LINE)
            self.y += 18
        self.y += 10

    def write(self, pdf):
        if self.y > 787:
            raise ValueError(f"Contenu trop bas: {self.y:.1f} points")
        pdf.savefig(self.figure, dpi=72)


def audit(pdf):
    p = Page(1, "Audit du projet", "PM2,5 et plantation à Québec",
             "Rapport de réalisation  ·  4 décembre 2026")
    p.callout("Périmètre du travail", "Extension cartographique et statistique sur la branche Rcode. La comparaison a été faite avec le main de GitHub au commit 5cead318bbaeacbe9b18c41edc9043cc01fd0e06.")
    p.heading("Ce que les branches faisaient déjà")
    p.paragraph("GitHub main segmente des images aériennes avec un U-Net à encodeur ResNet-18. Ses classes distinguent arbres, sol potentiellement plantable, surfaces non plantables et eau. Elles décrivent le sol et pourront renseigner la faisabilité et la canopée.")
    p.paragraph("Rcode ajoute le contrôle qualité RevolvAir et un modèle linéaire mixte sur log(PM2,5 + 1), avec effets aléatoires par site et par jour. Il estime des pentes par saison pour la température et l’humidité. La pente d’humidité varie aussi selon l’instrument. Le vent et la pluie servent de variables de contrôle.")
    p.paragraph("Le rang du PDF choisit l’instrument prioritaire d’un site. L’extension ajoute la grille, le report aux rues et le classement de plantation.", size=9.8)
    p.heading("Humidité et capteurs défaillants")
    p.paragraph("Le script R conserve l’humidité moyenne ECCC comme covariable. Le seuil de 80 % sert uniquement à compter des heures dans le fichier météo. Aucune mesure PM2,5 n’est retirée sur ce seuil. RevolvAir a publié une correction EPA tenant compte de l’humidité pour sa série 2022–2023. Le PDF laisse ouverte la correction déjà appliquée dans l’export 2025.")
    p.paragraph("Au pas de 30 minutes, le R contrôle les valeurs hors 0–500 µg/m³, les drapeaux qualité, la taille de l’échantillon, le désaccord A/B (> 5 µg/m³ et > 35 %) et les pointes isolées. Il filtre les zéros suspects et les stations insuffisamment couvertes. Des obstructions peuvent créer des pics ou des séries de zéros. La cause d’une anomalie exige un diagnostic du capteur.")
    p.paragraph("Le filtre décrit comme « une heure » dans le PDF vérifie au plus deux lignes successives. Il ne vérifie pas les intervalles horaires manquants. Deux lignes voisines peuvent ainsi représenter une autre durée, notamment dans les séries horaires.", size=9.8)
    p.paragraph("Les sites 469, 501 et 1267 concentrent 75 % des résidus extrêmes selon le PDF. Un pic réel reste plausible au site 501. Le site 1260 est suspect. L’ancienne carte écarte les quatre sites par ses drapeaux de diagnostic. Les moyennes archivées ne permettent pas de réexaminer les maxima ni d’attribuer les anomalies aux insectes.")
    p.heading("Deux versions du traitement")
    p.paragraph("Le fichier regles_traitement_pm25.pdf décrit 49 sites et 14 307 journées-site dans le réseau de 2025, y compris hors Québec. La carte historique suit une autre chaîne, avec 106 stations, un seuil de 50 % de zéros au filtrage et une imputation Tobit. Le d6 journalier du R applique > 10 % de zéros suspects et ne fait pas cette imputation.")
    p.write(pdf)


def results(pdf, stats):
    p = Page(2, "Carte et apprentissage", "Estimer entre les capteurs",
             "La maille indique le pas de visualisation. Le domaine de support dépend des stations disponibles.")
    p.metrics([(count(stats['model_stations']), "stations d’appui"),
               (count(stats['supported_cells']), "mailles avec estimation"),
               (count(stats['supported_residential']), "mailles résidentielles estimées")])
    p.heading("Données et variables générées")
    p.paragraph(f"Parmi {count(stats['all_stations'])} stations de l’archive, {count(stats['municipal_stations'])} sont dans la ville. La carte utilise les moyennes annuelles imputées de l’ancienne carte, avec ses filtres de qualité et de redondance. La vérification de sensibilité aux moyennes nettoyées de 30 minutes combine les effets de l’imputation et de l’agrégation.")
    p.paragraph(f"À {count(stats['grid_size_m'])} m, la grille compte {count(stats['grid_cells'])} mailles municipales dont {count(stats['residential_cells'])} avec un centre à usage résidentiel ou mixte résidentiel. La carte renseigne la distance au capteur le plus proche et les poids des voisins. Vieux-Limoilou, Lairet et Maizerets regroupent 20 des 25 stations utilisées.")
    p.heading("Interpolation et validation")
    p.paragraph("L’IDW est une régression spatiale légère qui pondère les stations par l’inverse du carré de la distance. Pour interpoler, elle exige au moins deux stations dans un rayon de 2 km et un point dans l’enveloppe des stations. Les zones sans appui demeurent visibles.")
    validation = stats["validation"]
    methods = [("idw", "IDW (puissance 2)"), ("nearest", "Plus proche voisin"), ("median", "Médiane des stations")]
    comparisons = validation["comparable_folds"]
    common = validation["common_site_count"]
    p.paragraph(f"Une station retirée à la fois. {count(common)} tests comparables sur {count(validation['site_count'])} sites. Erreurs en µg/m³.", size=9.6, gap=6)
    p.validation_table([(label, *(comparisons[key][metric] for metric in ("mae", "rmse", "bias"))) for key, label in methods])
    p.paragraph("La médiane prédit mieux les points retirés. Les 20 tests de l’IDW sont tous dans La Cité-Limoilou. L’imputation de l’archive a pu partager de l’information entre stations, ce qui limite la portée de cette validation.", size=9.7)
    p.heading("Routes et zones résidentielles")
    p.paragraph(f"{count(stats['roads'])} axes reçoivent une valeur constante sur les tronçons du même nom dans Québec. Une station est associée par nom concordant à 80 m au plus, sinon par proximité d’une artère, d’un collecteur ou d’une autoroute à 45 m au plus. Si plusieurs stations sont associées, leur médiane est retenue. L’affectation routière est présumée.")
    if stats.get("sensitivity"):
        diff = stats["sensitivity"]
        delta = decimal(diff["median_abs_station_change"])
        max_delta = decimal(diff["max_abs_station_change"])
        p.callout("Sensibilité au résumé de station", f"Entre les deux agrégations, l’écart absolu médian est de {delta} µg/m³, avec un maximum de {max_delta} µg/m³.")
    p.write(pdf)


def scenario(pdf, stats):
    p = Page(3, "Scénario et reproduction", "Comparer les priorités")
    p.heading("Scénario d’un arbre")
    p.paragraph("Avec « Placer un arbre », cliquer dans une maille couverte. Le scénario suppose 1 % de baisse au point choisi par défaut, puis une décroissance linéaire jusqu’à zéro à 100 m. La carte affiche la zone d’influence. Le CSV donne la baisse aux centres de mailles.")
    if stats.get("pm25_range"):
        low, high = (decimal(value / 100, 3) for value in stats["pm25_range"])
        p.paragraph(f"Sur cette carte, cette hypothèse donne {low} à {high} µg/m³ de baisse au point de plantation selon la maille choisie. L’effet réel dépend du vent, de la rue et des arbres.", size=9.7)
    p.heading("Score et faisabilité")
    p.paragraph(f"{count(stats['priorities'])} mailles résidentielles sont classées. Le score de 0 à 100 combine le niveau de pollution ramené à l’intervalle 0–1 et le déficit de canopée. Ce déficit correspond à l’écart positif entre la cible municipale et l’indice 2020, divisé par la cible. Il s’applique au quartier entier.")
    p.paragraph("Les poids sont 60 pour la pollution, 25 pour le déficit et 15 pour l’exposition si elle est fournie. Ils sont normalisés selon les variables disponibles. Les rangs sont comparables entre emplacements ayant les mêmes critères. La faisabilité des mailles reste à confirmer sur place.", size=9.7)
    if stats.get("top_priorities"):
        top = stats["top_priorities"][0]
        p.paragraph(f"La maille {top['id']} à {top['quartier']} arrive première ({decimal(top['priority_score'], 1)}/100). Son score vient des PM2,5 ({decimal(top['pm25'])} µg/m³) avec un déficit nul. La canopée du quartier en 2020 ({count(top['canopy_pct'])} %) dépassait sa cible ({count(top['canopy_target_pct'])} %).", size=9.7)
    p.heading("Relancer l’analyse")
    p.command("py -3.9 data/v2.T/generer_carte_pm25.py")
    p.paragraph("Le générateur écrit un instantané HTML dans figures/carte_pm25_quebec.html. Après un retraitement, relancer le générateur puis actualiser l’onglet. La carte fonctionne hors ligne. Le masque d’utilisation du sol à 10 m classe le centre des mailles.", size=9.8)
    p.paragraph("Pour lancer le traitement R et refaire la carte, placer 30min_mean_2025.csv et stations_with_data.csv dans data/raw/revolvair_30min_mean_2025/ et ajouter --retraiter. Le script R exige data.table. Préciser --rscript si R est hors PATH ou --journees pour lire un CSV d6 déjà traité.", size=9.8)
    p.paragraph("Le mode d6 affiche le maximum des moyennes journalières et compte les jours très élevés. Le fichier --candidats sert à documenter la faisabilité et l’exposition locale. Une estimation de l’effet d’un arbre demanderait des mesures avant et après plantation avec des sites témoins.", size=9.8)
    p.heading("Sources")
    p.source("RevolvAir 2025 · données de PM2,5 sous licence CC BY-NC-SA 4.0", "https://revolvair.org/")
    p.source("RevolvAir · pannes des capteurs et valeurs aberrantes", "https://revolvair.org/quand-les-capteurs-font-defaut/")
    p.source("RevolvAir · exemple publié de correction par l’humidité", "https://revolvair.org/animationpm25/")
    p.source("Environnement et Changement climatique Canada · données météorologiques", "https://climat.meteo.gc.ca/")
    p.source("Ville de Québec · Bilan de la Vision de l’arbre, indices 2020 et cibles, p. 32 à 34",
             "https://www.ville.quebec.qc.ca/apropos/planification-orientations/environnement/milieuxnaturels/docs/bilan_vision_arbre_2015_2020.pdf#page=32")
    p.source("Gromke et Ruck (2007) · effets des arbres sur la dispersion en rue encaissée", "https://doi.org/10.1016/j.atmosenv.2006.12.043")
    for key, source in stats.get("sources", {}).items():
        if isinstance(source, str):
            label, url = key, source
        else:
            label = source.get("name") or source.get("title") or key
            url = source.get("url")
            if source.get("license"):
                label += " · " + source["license"]
        if url and "bilan_vision_arbre" not in url:
            p.source(label, url)
    p.write(pdf)


def main():
    stats = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    result = Path(sys.argv[2])
    staged = result.with_suffix(".partial.pdf")
    with PdfPages(staged, metadata={"Title": "PM2,5 et plantation à Québec",
                                  "Subject": "Audit, interpolation et priorités sur les données RevolvAir 2025",
                                  "CreationDate": datetime(2026, 12, 4, tzinfo=timezone(-timedelta(hours=5)))}) as pdf:
        audit(pdf)
        results(pdf, stats)
        scenario(pdf, stats)
    staged.replace(result)


if __name__ == "__main__":
    main()
