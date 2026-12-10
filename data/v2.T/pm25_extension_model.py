"""Spatial regression on one cleaned 2025 PM2.5 summary per site."""

from dataclasses import dataclass
from math import cos, hypot, isclose, isfinite, radians, sqrt
from statistics import median


METRES_PER_DEGREE = 111_195.08
DEFAULT_RADIUS_M = 2_000
DEFAULT_TREE_RADIUS_M = 100
DEFAULT_TREE_REDUCTION = 0.01
PRIORITY_WEIGHTS = {"pm25": 0.60, "deficit": 0.25, "exposure": 0.15}


def _cross(origin, a, b):
    ax, ay = a[0] - origin[0], a[1] - origin[1]
    bx, by = b[0] - origin[0], b[1] - origin[1]
    return ax * by - ay * bx


def _hull(points):
    points = sorted(set(points))
    if len(points) < 3:
        return points

    def half(sequence):
        boundary = []
        for point in sequence:
            while len(boundary) >= 2 and _cross(*boundary[-2:], point) <= 0:
                boundary.pop()
            boundary.append(point)
        return boundary[:-1]

    return half(points) + half(reversed(points))


def _within_hull(point, hull):
    return len(hull) >= 3 and all(
        _cross(a, b, point) >= -0.0001
        for a, b in zip(hull, hull[1:] + hull[:1])
    )


@dataclass(frozen=True)
class _Site:
    station_ids: tuple
    xy: tuple
    pm25: float


def _metrics(errors, total):
    n = len(errors)
    return {
        "n": n,
        "coverage": n / total if total else None,
        "mae": sum(abs(error) for error in errors) / n if n else None,
        "rmse": sqrt(sum(error * error for error in errors) / n) if n else None,
        "bias": sum(errors) / n if n else None,
    }


class SpatialPM25:
    """Inverse-square distance regression with an explicit support mask.

    Each input is a dict with ``station_id``, ``lat``, ``lon`` and ``pm25``.
    Coordinates are WGS84. A location gets an estimate only within the site
    hull and with at least ``min_neighbors`` sites within ``max_distance_m``.
    Exact matches return the site summary. Identical coordinates form one
    site so that colocated records cannot leak into held-out folds.
    """

    def __init__(self, stations, *, max_distance_m=DEFAULT_RADIUS_M, min_neighbors=2):
        if not isfinite(max_distance_m) or max_distance_m <= 0:
            raise ValueError("Le rayon d’interpolation doit être strictement positif.")
        if not isinstance(min_neighbors, int) or min_neighbors < 2:
            raise ValueError("L’interpolation exige au moins deux sites voisins.")

        coordinates = {}
        for station in stations:
            lat = float(station["lat"])
            lon = float(station["lon"])
            value = float(station["pm25"])
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("Coordonnées de station invalides.")
            if not isfinite(value) or value < 0:
                raise ValueError("Une moyenne de PM2.5 doit être finie et positive ou nulle.")
            coordinates.setdefault((lat, lon), []).append((station["station_id"], value))

        self._origin_lat = median([lat for lat, _ in coordinates]) if coordinates else 0
        self._origin_lon = median([lon for _, lon in coordinates]) if coordinates else 0
        self._metres_per_lon = METRES_PER_DEGREE * cos(radians(self._origin_lat))
        self._sites = [
            _Site(
                station_ids=tuple(station_id for station_id, _ in records),
                xy=self._xy(lat, lon),
                pm25=median(value for _, value in records),
            )
            for (lat, lon), records in coordinates.items()
        ]
        self._boundary = _hull(site.xy for site in self._sites)
        self.max_distance_m = max_distance_m
        self.min_neighbors = min_neighbors
        self.validation = self._validate()

    def _xy(self, lat, lon):
        return (
            (lon - self._origin_lon) * self._metres_per_lon,
            (lat - self._origin_lat) * METRES_PER_DEGREE,
        )

    def distance_m(self, lat_a, lon_a, lat_b, lon_b):
        """Use the same local metre conversion as the regression."""
        ax, ay = self._xy(lat_a, lon_a)
        bx, by = self._xy(lat_b, lon_b)
        return hypot(ax - bx, ay - by)

    def _neighbors(self, xy, sites):
        x, y = xy
        return sorted(
            ((hypot(x - site.xy[0], y - site.xy[1]), site) for site in sites),
            key=lambda item: item[0],
        )

    def predict(self, lat, lon):
        """Return the estimate, support indicators and its station weights."""
        lat, lon = float(lat), float(lon)
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError("Coordonnées de prédiction invalides.")
        xy = self._xy(lat, lon)
        return self._predict(xy, self._neighbors(xy, self._sites), self._boundary)

    def _predict(self, xy, neighbors, hull):
        local = [
            (distance, site) for distance, site in neighbors
            if distance <= self.max_distance_m
        ]
        in_hull = _within_hull(xy, hull)
        nearest = neighbors[0][0] if neighbors else None
        result = {
            "pm25": None,
            "nearest_m": nearest,
            "neighbors": len(local),
            "effective_neighbors": None,
            "in_hull": in_hull,
            "coverage": "outside_hull",
            "contributors": [],
            "local_spread": None,
        }
        if nearest is None:
            result["coverage"] = "no_stations"
            return result
        if nearest == 0:
            local = local[:1]
            weights = [1.0]
            result["coverage"] = "station_location"
        elif not in_hull:
            return result
        elif len(local) < self.min_neighbors:
            result["coverage"] = "too_few_neighbors"
            return result
        else:
            weights = [(nearest / distance) ** 2 for distance, _ in local]
            total = sum(weights)
            weights = [weight / total for weight in weights]
            result["coverage"] = "interpolated"

        pm25 = sum(weight * site.pm25 for (_, site), weight in zip(local, weights))
        result.update({
            "pm25": pm25,
            "effective_neighbors": 1 / sum(weight * weight for weight in weights),
            "contributors": [
                {"station_id": site.station_ids[0], "station_ids": list(site.station_ids),
                 "distance_m": distance, "pm25": site.pm25, "weight": weight}
                for (distance, site), weight in zip(local, weights)
            ],
            "local_spread": sqrt(sum(
                weight * (site.pm25 - pm25) ** 2 for (_, site), weight in zip(local, weights)
            )),
        })
        return result

    def _validate(self):
        folds = []
        all_errors = {"idw": [], "nearest": [], "median": []}
        common_errors = {method: [] for method in all_errors}
        for held_out in self._sites:
            train = [site for site in self._sites if site is not held_out]
            neighbors = self._neighbors(held_out.xy, train)
            result = self._predict(held_out.xy, neighbors, _hull(site.xy for site in train))
            predictions = {
                "idw": result["pm25"],
                "nearest": neighbors[0][1].pm25 if neighbors else None,
                "median": median(site.pm25 for site in train) if train else None,
            }
            errors = {
                method: value - held_out.pm25 if value is not None else None
                for method, value in predictions.items()
            }
            for method, error in errors.items():
                if error is not None:
                    all_errors[method].append(error)
                    if errors["idw"] is not None:
                        common_errors[method].append(error)
            folds.append({
                "station_id": held_out.station_ids[0],
                "station_ids": list(held_out.station_ids),
                "observed": held_out.pm25,
                "predictions": predictions,
                "errors": errors,
                "coverage": result["coverage"],
                "nearest_m": result["nearest_m"],
            })

        n = len(folds)
        comparable = len(common_errors["idw"])
        common_metrics = {method: _metrics(errors, n) for method, errors in common_errors.items()}
        idw_mae = common_metrics["idw"]["mae"]
        median_mae = common_metrics["median"]["mae"]
        return {
            "selected_rule": "idw",
            "rule_selection": "fixed_a_priori",
            "validation_design": "leave_one_site_out",
            "site_count": n,
            "common_site_count": comparable,
            "max_distance_m": self.max_distance_m,
            "min_neighbors": self.min_neighbors,
            "all_folds": {method: _metrics(errors, n) for method, errors in all_errors.items()},
            "comparable_folds": common_metrics,
            "mae_gain_vs_median": median_mae - idw_mae if comparable else None,
            "folds": folds,
        }


def tree_scenario(pm25, distance_m, *, reduction_fraction=DEFAULT_TREE_REDUCTION,
                  radius_m=DEFAULT_TREE_RADIUS_M):
    """Apply a hypothetical linear, local reduction to a supported estimate.

    The reduction fraction at the tree and the radius are scenario inputs.
    Neither parameter is learned from the PM2.5 data.
    """
    if not 0 <= reduction_fraction <= 1:
        raise ValueError("La réduction au point de plantation doit être dans [0, 1].")
    if not isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Le rayon du scénario doit être strictement positif.")
    if not isfinite(distance_m) or distance_m < 0:
        raise ValueError("La distance à l’arbre doit être finie et positive ou nulle.")
    if pm25 is None:
        return {"before": None, "after": None, "delta": None, "fraction": None}

    fraction = reduction_fraction * max(0, 1 - distance_m / radius_m)
    delta = pm25 * fraction
    return {"before": pm25, "after": pm25 - delta, "delta": delta, "fraction": fraction}


def rank_priorities(candidates):
    """Attach a screening score and rank within comparable candidate groups.

    The score expresses relative PM2.5, optionally together with measured
    canopy deficit and residential exposure (each scaled to [0, 1]). Missing
    factors define a separate cohort. Known unplantable locations are excluded.
    Unknown feasibility is carried through as an explicit status.
    """
    ranked = []
    groups = {}
    for candidate in candidates:
        result = {**candidate, "priority_score": None, "priority_rank": None,
                  "priority_group": None, "priority_factors": None}
        ranked.append(result)
        pm25 = candidate.get("pm25")
        if pm25 is None:
            result["priority_status"] = "unsupported"
            continue
        if not isfinite(pm25) or pm25 < 0:
            raise ValueError("Une moyenne de PM2.5 doit être finie et positive ou nulle.")
        if candidate.get("feasible") is False:
            result["priority_status"] = "infeasible"
            continue

        factors = tuple(factor for factor in PRIORITY_WEIGHTS if candidate.get(factor) is not None)
        for factor in factors[1:]:
            if not 0 <= candidate[factor] <= 1:
                raise ValueError(f"Le facteur {factor} doit être dans [0, 1].")
        result["priority_group"] = "+".join(factors)
        result["priority_status"] = (
            "feasible" if candidate.get("feasible") is True else "feasibility_unknown"
        )
        groups.setdefault(factors, []).append(result)

    for factors, group in groups.items():
        pm25_min = min(candidate["pm25"] for candidate in group)
        pm25_max = max(candidate["pm25"] for candidate in group)
        total_weight = sum(PRIORITY_WEIGHTS[factor] for factor in factors)
        for candidate in group:
            relative_pm25 = (
                (candidate["pm25"] - pm25_min) / (pm25_max - pm25_min)
                if not isclose(pm25_min, pm25_max) else 0.5
            )
            values = {**candidate, "pm25": relative_pm25}
            components = {
                factor: {
                    "value": values[factor],
                    "weight": PRIORITY_WEIGHTS[factor] / total_weight,
                }
                for factor in factors
            }
            candidate["priority_factors"] = components
            candidate["priority_score"] = 100 * sum(
                component["value"] * component["weight"] for component in components.values()
            )

        last_score = None
        for index, candidate in enumerate(
            sorted(group, key=lambda row: -row["priority_score"]), start=1
        ):
            score = candidate["priority_score"]
            if last_score is None or not isclose(score, last_score):
                rank = index
                last_score = score
            candidate["priority_rank"] = rank
    return ranked
