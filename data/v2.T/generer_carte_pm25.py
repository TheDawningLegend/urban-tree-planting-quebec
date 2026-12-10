"""Régénérer la carte PM2.5 de Québec à partir du d6 ou des agrégats archivés."""

import argparse
import csv
import io
import json
import math
import os
import re
import shutil
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from pm25_canopee import load_canopy
from pm25_extension_model import SpatialPM25, rank_priorities
from pm25_spatial import classify_stations, load_spatial, road_layer


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "pm25"
FIGURES = ROOT / "figures"
DEFAULT_RDS = BASE / "pm25.rds"
DEFAULT_ARCHIVE = FIGURES / "carte_capteurs.html"
RAW = ROOT / "data" / "raw" / "revolvair_30min_mean_2025"
RAW_FILES = ("30min_mean_2025.csv", "stations_with_data.csv")
LATITUDE_ORIGIN = 46.825
METRES_PER_DEGREE = 111195.08
PROJECTION = {"lon": -71.245, "lat": LATITUDE_ORIGIN,
              "x": METRES_PER_DEGREE * math.cos(math.radians(LATITUDE_ORIGIN)),
              "y": METRES_PER_DEGREE}
KNOWN_SUSPECTS = {469, 501, 1260, 1267}


def to_xy(lon, lat):
    return ((lon - PROJECTION["lon"]) * PROJECTION["x"],
            (lat - PROJECTION["lat"]) * PROJECTION["y"])


def to_lonlat(x, y):
    return (x / PROJECTION["x"] + PROJECTION["lon"],
            y / PROJECTION["y"] + PROJECTION["lat"])


def concentration(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) and 0 <= value <= 500 else None


def archived_stations(path):
    content = path.read_text(encoding="utf-8")
    start = re.search(r"\bconst\s+stations\s*=\s*", content)
    if not start:
        raise ValueError(f"Données intégrées introuvables dans {path}")
    rows, _ = json.JSONDecoder().raw_decode(content, start.end())
    stations = []
    for row in rows:
        pm25 = concentration(row["imputation_moyenne"])
        if not row["retenue"]:
            reason = row["raison_exclusion"] or "couverture insuffisante"
        elif row["a_ecarter"]:
            reason = row["signalements"] or "diagnostic défavorable"
        elif row["redondante_a_retirer"]:
            reason = "redondance signalée dans la carte d’origine"
        else:
            reason = None
        stations.append({
            "station_id": row["station_id"], "name": row["name"],
            "lat": row["lat"], "lon": row["long"], "pm25": pm25,
            "type": "citoyen" if row["source_id"] in (1, 9) else
                    "expérimental" if row["source_id"] == 10 else "officiel",
            "available_pm25": pm25 if pm25 is not None else concentration(row["nettoyage_moyenne"]),
            "alternative": concentration(row["nettoyage_moyenne"]),
            "days": row["n_jours_valides"], "imputed": row["part_imputee"],
            "removed": row["nettoyage_retirees"], "coverage": row["couverture"],
            "quality_notes": row["signalements"], "exclusion": reason,
        })
    return stations, len(stations)


def daily_stations(stream, spatial):
    groups = defaultdict(dict)
    metadata = {}
    site_ids = set()
    for row in csv.DictReader(stream):
        lon, lat = float(row["long"]), float(row["lat"])
        site_id = int(row["site_id"])
        site_ids.add(site_id)
        if not spatial.contains(lon, lat):
            continue
        metadata.setdefault(site_id, {
            "station_id": site_id, "name": row["nom"], "lon": lon, "lat": lat,
            "type": row.get("type_instrument", ""),
        })
        day = date.fromisoformat(row["date"])
        pm25 = concentration(row["pm25"])
        if day.year == 2025 and pm25 is not None:
            if day in groups[site_id]:
                raise ValueError(f"Jour dupliqué pour le site {site_id} ({day})")
            groups[site_id][day] = pm25

    network = defaultdict(list)
    for values in groups.values():
        for day, value in values.items():
            network[day].append(value)
    medians = {day: statistics.median(values) for day, values in network.items() if len(values) >= 5}

    stations = []
    for site_id, details in metadata.items():
        days = groups[site_id]
        daily = list(days.values())
        high_count = sum(value > medians[day] + 35 and value > 4 * max(medians[day], 1)
                         for day, value in days.items() if day in medians)
        mean = statistics.fmean(daily) if daily else None
        notes = []
        if site_id in KNOWN_SUSPECTS:
            notes.append("site signalé dans le PDF")
        if high_count:
            notes.append(f"{high_count} jour(s) très haut(s) par rapport au réseau")
        reason = "moins de 183 jours valides" if len(days) < 183 else None
        if site_id in KNOWN_SUSPECTS:
            reason = "site signalé dans le PDF, à vérifier sur les séries sources"
        stations.append({
            **details, "pm25": mean, "available_pm25": mean,
            "alternative": statistics.median(daily) if daily else None,
            "days": len(days), "coverage": len(days) / 365, "imputed": None,
            "daily_max": max(daily) if daily else None, "quality_notes": "; ".join(notes),
            "exclusion": reason,
        })
    return stations, len(site_ids)


def find_rscript(supplied):
    if supplied is not None:
        if not supplied.is_file():
            raise FileNotFoundError(f"Rscript introuvable : {supplied}")
        return str(supplied.resolve())
    on_path = shutil.which("Rscript")
    if on_path:
        return on_path
    if os.name == "nt":
        program_files = Path(os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles", "C:/Program Files"))
        installations = list((program_files / "R").glob("R-*/bin/Rscript.exe"))
        if installations:
            latest = max(installations, key=lambda path: tuple(map(int, re.findall(r"\d+", path.parents[1].name))))
            return str(latest)
    raise FileNotFoundError("Rscript introuvable. Ajoutez-le au PATH ou indiquez son chemin avec --rscript.")


def preprocess(rscript):
    missing = [name for name in RAW_FILES if not (RAW / name).is_file()]
    if missing:
        relative_folder = RAW.relative_to(ROOT).as_posix()
        raise FileNotFoundError(f"Fichiers RevolvAir manquants dans {relative_folder}/ : {', '.join(missing)}")
    command = [find_rscript(rscript), "--vanilla", str(ROOT / "src" / "download_traitement_pm25.R")]
    subprocess.run(command, cwd=ROOT, check=True)
    if not DEFAULT_RDS.is_file():
        raise FileNotFoundError(f"Le traitement R n’a pas produit {DEFAULT_RDS.relative_to(ROOT)}.")


def station_input(args, spatial):
    if args.journees:
        with args.journees.open(encoding="utf-8-sig", newline="") as stream:
            stations, total = daily_stations(stream, spatial)
            return stations, total, "CSV quotidien d6"
    rds = args.rds if args.rds is not None else DEFAULT_RDS
    if args.archive is None and (args.rds is not None or args.retraiter or rds.exists()):
        if not rds.is_file():
            raise FileNotFoundError(f"Fichier RDS introuvable : {rds}")
        command = [
            find_rscript(args.rscript), "--vanilla", "-e",
            'if (.Platform$OS.type == "windows") invisible(Sys.setlocale("LC_CTYPE", "English_United States.utf8")); '
            'd <- readRDS(commandArgs(TRUE)[1]); '
            'write.csv(d, stdout(), row.names = FALSE, na = "")',
            str(rds.resolve()),
        ]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode:
            raise ValueError(f"Échec de la lecture du RDS {rds}.\n{result.stderr.strip()}")
        stations, total = daily_stations(io.StringIO(result.stdout), spatial)
        return stations, total, "RDS quotidien d6"
    archive = args.archive or DEFAULT_ARCHIVE
    stations, total = archived_stations(archive)
    return stations, total, f"Agrégats annuels imputés de {archive.name}"


def grid_for(spatial, model, size):
    west, south, east, north = spatial.bounds
    xmin, ymin = to_xy(west, south)
    xmax, ymax = to_xy(east, north)
    for row in range(math.floor(ymin / size), math.ceil(ymax / size)):
        for col in range(math.floor(xmin / size), math.ceil(xmax / size)):
            x, y = (col + 0.5) * size, (row + 0.5) * size
            lon, lat = to_lonlat(x, y)
            if not spatial.contains(lon, lat):
                continue
            residential = spatial.is_residential(lon, lat)
            estimate = model.predict(lat, lon)
            value = estimate["pm25"]
            yield {
                "id": f"{col}:{row}", "x": x, "y": y,
                "lon": round(lon, 6), "lat": round(lat, 6),
                "residential": residential,
                "pm25": round(value, 3) if value is not None else None,
                "nearest_m": round(estimate["nearest_m"], 1), "neighbors": estimate["neighbors"],
                "effective_neighbors": estimate["effective_neighbors"], "local_spread": estimate["local_spread"],
                "coverage": estimate["coverage"], "contributors": estimate["contributors"],
            }


def optional_fraction(value):
    if value is None or not value.strip():
        return None
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError("Les variables déficit et exposition doivent être entre 0 et 1.")
    return number


def candidate_sites(path, spatial, model, canopy):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            lon, lat = float(row["lon"]), float(row["lat"])
            if not spatial.contains(lon, lat):
                continue
            feasible = (row.get("feasible") or "").strip().lower()
            official_canopy = canopy.lookup(lon, lat) or {}
            supplied_deficit = optional_fraction(row.get("deficit"))
            yield {
                **(official_canopy if supplied_deficit is None else {}),
                "id": row["id"], "lon": lon, "lat": lat,
                "pm25": model.predict(lat, lon)["pm25"],
                "deficit": official_canopy.get("deficit") if supplied_deficit is None else supplied_deficit,
                "exposure": optional_fraction(row.get("exposure")),
                "feasible": {"true": True, "false": False, "1": True, "0": False}.get(feasible),
            }


def sensitivity(stations):
    alternate = [{**row, "pm25": row["alternative"]} for row in stations
                 if row["alternative"] is not None]
    if len(alternate) != len(stations):
        return None
    challenger = SpatialPM25(alternate)
    differences = {}
    for station in stations:
        site_id = station["station_id"]
        differences[site_id] = abs(station["pm25"] - station["alternative"])
    return {
        "median_abs_station_change": statistics.median(differences.values()),
        "max_abs_station_change": max(differences.values()),
        "alternative_validation": challenger.validation,
    }


def write_text_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)


def generate(args):
    spatial = load_spatial(args.spatial)
    canopy = load_canopy(args.canopee)
    all_stations, total, source = station_input(args, spatial)
    municipal = [row for row in all_stations if spatial.contains(row["lon"], row["lat"])]
    municipal = classify_stations(municipal, spatial)
    usable = [row for row in municipal if row["exclusion"] is None and row["pm25"] is not None]
    if len(usable) < 3:
        raise ValueError("Au moins trois sites utilisables dans la ville sont nécessaires à la validation.")
    model = SpatialPM25(usable)
    grid = list(grid_for(spatial, model, args.maille_metres))
    covered = [row for row in grid if row["pm25"] is not None]
    residential = [row for row in grid if row["residential"]]
    supported_residential = [row for row in covered if row["residential"]]
    roads = road_layer(usable, spatial, value_key="pm25")
    if args.candidats:
        points = list(candidate_sites(args.candidats, spatial, model, canopy))
    else:
        points = [
            {**(canopy.lookup(row["lon"], row["lat"]) or {}),
             **{key: row[key] for key in ("id", "x", "y", "pm25")}, "feasible": None}
            for row in supported_residential
        ]
    priorities = rank_priorities(points)
    ranked = [row for row in priorities if row["priority_score"] is not None]

    counts = Counter(row.get("context") for row in usable)
    quality = Counter(row["exclusion"] for row in municipal if row["exclusion"])
    stats = {
        "source": source, "all_stations": total,
        "municipal_stations": len(municipal), "model_stations": len(usable),
        "grid_cells": len(grid), "supported_cells": len(covered),
        "residential_cells": len(residential), "supported_residential": len(supported_residential),
        "roads": len(roads["features"]), "priorities": len(ranked),
        "priority_groups": dict(Counter(row["priority_group"] for row in ranked)),
        "validation": model.validation, "sensitivity": sensitivity(usable),
        "grid_size_m": args.maille_metres, "sources": spatial.sources,
        "station_contexts": dict(counts), "quality_exclusions": dict(quality),
        "bounds": spatial.bounds,
        "pm25_range": [min(row["pm25"] for row in covered), max(row["pm25"] for row in covered)] if covered else [],
        "road_names": [feature["properties"].get("road_name") for feature in roads["features"]],
        "candidate_file": args.candidats.name if args.candidats else None,
        "top_priorities": sorted(ranked, key=lambda row: (row["priority_group"], row["priority_rank"]))[:5],
    }
    map_data = {
        "boundary": spatial.boundary, "projection": PROJECTION,
        "stations": municipal, "roads": roads["features"], "grid": grid,
        "priorities": priorities, "stats": stats,
        "neighborhoods": getattr(canopy, "labels", []),
    }
    content = (Path(__file__).with_name("carte_pm25_modele.html")).read_text(encoding="utf-8")
    payload = json.dumps(map_data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    write_text_atomic(args.stats, json.dumps(stats, ensure_ascii=False, allow_nan=False, indent=2))
    write_text_atomic(args.sortie, content.replace("__DONNEES_PM25__", payload.replace("<", "\\u003c")))
    print(f"Source PM2.5 : {source}")
    print(f"{args.sortie} | {len(usable)} sites | {len(covered)}/{len(grid)} mailles | {len(roads['features'])} routes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial", type=Path, default=FIGURES / "quebec_spatial.geojson.gz")
    parser.add_argument("--canopee", type=Path, default=FIGURES / "quebec_canopee_quartiers.geojson")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="utiliser explicitement une carte d’agrégats archivés")
    source.add_argument("--journees", type=Path, help="CSV d6 (site_id, nom, lat, long, date, pm25)")
    source.add_argument("--rds", type=Path, help="RDS d6, avec data/pm25/pm25.rds détecté par défaut")
    source.add_argument("--retraiter", action="store_true", help="relancer le traitement R des CSV RevolvAir avant de créer la carte")
    parser.add_argument("--rscript", type=Path, help="chemin de Rscript si la détection automatique échoue")
    parser.add_argument("--candidats", type=Path, help="CSV (id, lon, lat, feasible, deficit, exposure)")
    parser.add_argument("--maille-metres", type=int, default=250, choices=range(100, 1001), metavar="100–1000")
    parser.add_argument("--sortie", type=Path, default=FIGURES / "carte_pm25_quebec.html")
    parser.add_argument("--stats", type=Path, default=BASE / "extension_stats.json")
    args = parser.parse_args()
    try:
        if args.sortie.resolve() == args.stats.resolve():
            raise ValueError("La carte HTML et les statistiques JSON doivent avoir des chemins distincts.")
        if args.retraiter:
            preprocess(args.rscript)
        generate(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        parser.exit(1, f"{err}\n")


if __name__ == "__main__":
    main()
