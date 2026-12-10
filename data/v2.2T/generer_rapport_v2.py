"""Produire le récapitulatif PDF de la carte PM2,5 V2."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(VERSION / "mpl-cache"))

import matplotlib as mpl
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, Rectangle


INK = "#142b33"
MUTED = "#47616a"
TEAL = "#0b685d"
BLUE = "#2878a8"
PALE = "#e8f1ee"
LINE = "#c9d8d7"
mpl.rcParams["pdf.fonttype"] = 42


def number(value, precision=0):
    if value is None:
        return "—"
    return f"{value:,.{precision}f}".replace(",", "\u202f").replace(".", ",")


class Page:
    def __init__(self, index, title, subtitle):
        self.figure = Figure(figsize=(8.27, 11.69), facecolor="white")
        self.renderer = RendererAgg(int(self.figure.bbox.width), int(self.figure.bbox.height), self.figure.dpi)
        self.axes = self.figure.add_axes((0, 0, 1, 1), xlim=(0, 100), ylim=(100, 0))
        self.axes.axis("off")
        self.rect(0, 0, 100, 16, INK)
        self.text(8, 3.2, "VILLE DE QUÉBEC   /   PM2,5 2025", 10, "#addcce", True)
        self.text(8, 6.2, title, 26, "white", True)
        self.text(8, 11.8, subtitle, 11, "#d9ebe8")
        self.axes.plot([8, 92], [95, 95], color=LINE, lw=0.8)
        self.text(8, 96.2, "CARTE V2  ·  DOSSIER v2.2T", 8, MUTED)
        self.text(92, 96.2, f"{index} / 2", 8, MUTED, align="right")
        self.y = 19.3

    def text(self, x, y, value, size=11, color=INK, bold=False, align="left", url=None):
        self.axes.text(x, y, value, fontsize=size, color=color, family="DejaVu Sans",
                       ha=align, va="top", weight="bold" if bold else "normal", url=url)

    def rect(self, x, y, width, height, color):
        self.axes.add_patch(Rectangle((x, y), width, height, facecolor=color, linewidth=0))

    def section(self, title):
        self.text(8, self.y, title, 13, TEAL, True)
        self.y += 2.9

    def paragraph(self, content):
        font = FontProperties(family="DejaVu Sans", size=10.2)
        max_width = self.figure.bbox.width * .835
        lines = []
        current = ""
        for word in content.split():
            candidate = f"{current} {word}" if current else word
            width, _, _ = self.renderer.get_text_width_height_descent(candidate, font, False)
            if width > max_width and current:
                lines.append(current)
                current = word
            else:
                current = candidate
        lines.append(current)
        for line in lines:
            self.text(8, self.y, line, 10.2)
            self.y += 1.86
        self.y += 1.2

    def metric_row(self, metrics):
        self.rect(8, self.y, 84, 9.5, PALE)
        for i, (value, label) in enumerate(metrics):
            x = 10 + i * 28
            self.text(x, self.y + 1.4, number(value), 19, TEAL, True)
            self.text(x, self.y + 5.5, label, 9, MUTED)
        self.y += 12.5

    def line(self, content, color=MUTED, url=None):
        self.text(8, self.y, content, 9.3, color, url=url)
        self.y += 2.18

    def save(self, pdf):
        if self.y > 94:
            raise ValueError("Le contenu dépasse la zone imprimable du rapport.")
        pdf.savefig(self.figure)


def example_diagram(page):
    y = page.y
    page.rect(8, y, 84, 13.8, "#f3f7f6")
    for x, title in ((10, "Entre deux capteurs de même usage"), (53, "Entre deux capteurs du même axe")):
        page.text(x, y + 1, title, 9, INK, True)
        page.text(x + 20, y + 10.1, "mi-distance", 8, MUTED, align="center")
    page.rect(10, y + 4, 20, 5.2, "#a4cce2")
    page.rect(30, y + 4, 20, 5.2, "#a0c8b9")
    for x in (20, 39):
        page.axes.add_patch(Circle((x, y + 6.6), 0.8, color=INK))
    page.axes.plot([54, 62, 73], [y + 8.2, y + 5.4, y + 6.7], color=BLUE, lw=3)
    page.axes.plot([73, 80, 90], [y + 6.7, y + 8, y + 5.4], color=TEAL, lw=3)
    for x, dy in ((54, 8.2), (90, 5.4)):
        page.axes.add_patch(Circle((x, y + dy), 0.8, color=INK))
    for x, dy in ((30, 6.6), (73, 6.7)):
        page.axes.plot([x, x], [y + 3.6, y + 9.5], ls=(0, (2, 2)), lw=0.7, color=INK)
        page.axes.add_patch(Circle((x, y + dy), 0.4, facecolor="white", edgecolor=INK, lw=0.8))
    page.y += 16.3


def geography(pdf, stats):
    model = stats["model"]
    test = model["evaluation"]
    metrics = test["modele"]
    p = Page(1, "Apprendre l’usage du sol", "Carte V2 des polygones résidentiels, industriels et autres")
    p.metric_row([(model["n_observations"], "polygones étiquetés"), (test["n_test"], "polygones de test"),
                  (len(model["variables"]), "variables de carte")])
    p.section("Un classifieur supervisé inspiré de main")
    p.paragraph(f"Le U-Net de main ({model['main_commit'][:7]}) apprend sur des images étiquetées. La V2 reprend l’apprentissage d’une classe par unité cartographique. Une forêt Extra Trees apprend les usages à partir de la forme des parcelles, des empreintes bâties et de la voirie. Les codes municipaux servent de cibles.")
    p.paragraph("Les variables les plus utilisées portent sur la plus grande empreinte du bâtiment, la superficie bâtie et la part bâtie. L’apprentissage a utilisé un nouveau fichier d’empreintes municipales de 30,46 Mo. Les autres couches étaient déjà disponibles dans le projet.")
    p.section("Validation sur des blocs géographiques réservés")
    p.paragraph(f"Les blocs de test mesurent {number(test['bloc_m'])} m de côté. Le F1 macro vaut {number(metrics['f1_macro'], 3)}, contre {number(test['reference_majoritaire']['f1_macro'], 3)} pour le classement majoritaire. Les scores ci-dessous concernent l’usage du sol.")
    for label, kind in (("Résidentiel", "residentiel"), ("Industriel", "industriel"), ("Autres usages", "autre")):
        score = metrics["par_classe"][kind]
        p.line(f"{label}  ·  précision {number(100 * score['precision'])} %   rappel {number(100 * score['recall'])} %   F1 {number(score['f1-score'], 2)}")
    p.y += 1.3
    p.paragraph("La classe industrielle reste exploratoire. Le score affiché au clic est un score de vote du modèle. Après validation, le modèle final a été réentraîné sur l’ensemble des polygones étiquetés.")
    p.section("Des contours qui suivent les polygones du terrain")
    p.paragraph("Les polygones de même classe sont regroupés dans leur quartier, puis limités à Québec. Les contours sont simplifiés à 2 m. L’eau reprend l’hydrographie municipale. Le libellé commercial / touristique désigne le groupe des autres usages, qui comprend aussi d’autres types de terrains.")
    p.line("GitHub · scripts d’apprentissage et d’imagerie de main", TEAL,
           f"https://github.com/TheDawningLegend/urban-tree-planting-quebec/tree/{model['main_commit']}")
    for key in ("usages", "voirie", "batiments"):
        source = stats["sources"][key]
        p.line(f"{source['name']}  ·  {source['license']}", TEAL, source["url"])
    p.save(pdf)


def limitations(pdf, stats):
    p = Page(2, "Découper les zones PM2,5", "Sous-zones, références et distances entre capteurs")
    p.metric_row([(stats["large_zones"], "grandes zones d’usage"), (stats["retained_stations"], "capteurs retenus"),
                  (stats["road_axes_anchored"], "axes avec une valeur")])
    p.section("Sous-zones arrêtées à mi-distance")
    p.paragraph("Le contexte du capteur est vérifié à partir de l’usage municipal. Chaque polygone reçoit le capteur local du même usage le plus proche. Lorsque des capteurs se partagent un polygone, la limite passe à égale distance. Une zone sans capteur local reprend les capteurs du même usage dans Québec et signale l’extrapolation.")
    p.paragraph(f"Les {number(stats['road_axes'])} composantes routières ont leur propre géométrie. Le partage se calcule à mi-chemin en suivant la route. Les routes et les usages sans capteur compatible restent visibles sans valeur.")
    example_diagram(p)
    p.section("Lecture et portée des valeurs")
    p.paragraph(f"Source PM2,5 · {stats['source']}. Grandes zones permet de choisir la moyenne ou la médiane des capteurs locaux. La fiche d’une sous-zone affiche le capteur et la distance. La plantation est réservée à la suite du projet.")
    p.paragraph("L’export GeoJSON WGS84 regroupe les zones, les routes et les capteurs pour de futures jointures géographiques avec la canopée.")
    p.line("py -3.9 data/v2.2T/generer_carte_v2.py", TEAL)
    p.section("Sources des mesures et limites")
    for key in ("pm25", "limites", "quartiers"):
        source = stats["sources"][key]
        license_text = f"  ·  {source['license']}" if source.get("license") else ""
        p.line(source["name"] + license_text, TEAL, source["url"])
    p.save(pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", type=Path, default=VERSION / "resultats_v2.json")
    parser.add_argument("--sortie", type=Path, default=ROOT / "figures" / "rapport_pm25_quebec_v2.pdf")
    args = parser.parse_args()
    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    if args.sortie.resolve() == (ROOT / "figures" / "rapport_pm25_quebec.pdf").resolve():
        parser.error("Choisissez un chemin de rapport propre à la V2.")
    args.sortie.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.sortie.parent) as directory:
        temporary = Path(directory) / args.sortie.name
        with PdfPages(temporary, metadata={"Title": "PM2,5 à Québec · Carte V2"}) as pdf:
            geography(pdf, stats)
            limitations(pdf, stats)
        temporary.replace(args.sortie)
    print(args.sortie)


if __name__ == "__main__":
    main()
