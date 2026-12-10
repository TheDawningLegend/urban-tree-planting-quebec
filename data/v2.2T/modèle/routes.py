"""Attribuer des mesures présumées routières par proximité sur un même axe."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import gzip
import heapq
import json
import math
from pathlib import Path
import re
import statistics
import unicodedata


ORIGIN_LON = -71.245
ORIGIN_LAT = 46.825
Y_METRES = 111195.08
X_METRES = Y_METRES * math.cos(math.radians(ORIGIN_LAT))
NAMED_LIMIT_M = 80
MAJOR_LIMIT_M = 45
ENDPOINT_LIMIT_M = 4
CARRIAGEWAY_LIMIT_M = 40
INDEX_STEP_M = 120
SOURCE = {"name": "Ville de Québec · Voies publiques", "url": "https://www.donneesquebec.ca/recherche/dataset/vque_18",
          "license": "CC BY 4.0"}


def normalize(value):
    ascii_text = unicodedata.normalize("NFKD", value or "").encode("ascii", "ignore").decode("ascii")
    return " ".join(re.findall(r"[a-z0-9]+", ascii_text.lower()))


def metric_xy(lon, lat):
    return (lon - ORIGIN_LON) * X_METRES, (lat - ORIGIN_LAT) * Y_METRES


def valid_value(station):
    value = station.get("pm25")
    return isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 500


@dataclass
class RoadSegment:
    coordinates: list
    metric: list
    cumulative: list
    length: float
    major: bool
    source_id: str

    @classmethod
    def make(cls, coordinates, major, source_id):
        metric = [metric_xy(*point) for point in coordinates]
        cumulative = [0.0]
        for a, b in zip(metric, metric[1:]):
            cumulative.append(cumulative[-1] + math.dist(a, b))
        return cls(coordinates, metric, cumulative, cumulative[-1], major, source_id)

    def project(self, location):
        x, y = location
        best = math.inf, 0.0
        for i, ((ax, ay), (bx, by)) in enumerate(zip(self.metric, self.metric[1:])):
            dx, dy = bx - ax, by - ay
            length_squared = dx * dx + dy * dy
            if length_squared == 0:
                continue
            fraction = max(0, min(1, ((x - ax) * dx + (y - ay) * dy) / length_squared))
            distance = math.hypot(x - ax - fraction * dx, y - ay - fraction * dy)
            along = self.cumulative[i] + fraction * math.sqrt(length_squared)
            best = min(best, (distance, along))
        return best

    def point_at(self, distance):
        if distance <= 0:
            return self.coordinates[0]
        if distance >= self.length:
            return self.coordinates[-1]
        i = bisect_left(self.cumulative, distance)
        if self.cumulative[i] == distance:
            return self.coordinates[i]
        a, b = self.coordinates[i - 1], self.coordinates[i]
        fraction = (distance - self.cumulative[i - 1]) / (self.cumulative[i] - self.cumulative[i - 1])
        return [round(a[0] + fraction * (b[0] - a[0]), 7), round(a[1] + fraction * (b[1] - a[1]), 7)]

    def between(self, start, end):
        middle = [coordinate for coordinate, distance in zip(self.coordinates, self.cumulative)
                  if start < distance < end]
        return [self.point_at(start), *middle, self.point_at(end)]


def connect(adjacency, a, b, length):
    adjacency[a].append((b, length))
    adjacency[b].append((a, length))


class Road:
    def __init__(self, feature):
        details = feature["properties"]
        self.id = details["road_id"]
        self.name = details["road_name"]
        self.named = details.get("named", True)
        self.classes = details.get("classes", [])
        words = normalize(self.name).split(maxsplit=1)
        self.full_name = " ".join(words)
        self.specific_name = words[1] if len(words) == 2 else self.full_name
        if words and words[-1] in {"rue", "avenue"}:
            self.specific_name = ""
        coordinates = feature["geometry"]["coordinates"]
        if feature["geometry"]["type"] == "LineString":
            coordinates = [coordinates]
        major_indices = set(details.get("major_segments", []))
        source_ids = details.get("segment_ids", [])
        self.segments = []
        for i, row in enumerate(coordinates):
            if len(row) < 2:
                continue
            segment = RoadSegment.make(row, i in major_indices, source_ids[i] if i < len(source_ids) else "")
            if segment.length > 0:
                self.segments.append(segment)
        self.links, self.components, self.segment_components = self.connect_components()

    def matches_name(self, station_name):
        if not self.named:
            return False
        return any(len(name) >= 5 and f" {name} " in station_name
                   for name in (self.full_name, self.specific_name))

    def connect_components(self):
        """Relier les extrémités proches et les chaussées du même tronçon officiel."""
        endpoints = [point for segment in self.segments for point in (segment.metric[0], segment.metric[-1])]
        relatives = defaultdict(list)
        blocks = defaultdict(list)
        links = {}
        for endpoint, (x, y) in enumerate(endpoints):
            i, j = math.floor(x / ENDPOINT_LIMIT_M), math.floor(y / ENDPOINT_LIMIT_M)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for other in blocks.get((i + dx, j + dy), ()):
                        if other // 2 != endpoint // 2:
                            distance = math.dist(endpoints[other], (x, y))
                            if distance <= ENDPOINT_LIMIT_M:
                                links[other, endpoint] = distance
            blocks[i, j].append(endpoint)
            source_id = self.segments[endpoint // 2].source_id
            if source_id:
                relatives[source_id].append(endpoint)

        for group in relatives.values():
            for endpoint in group:
                alternatives = [(math.dist(endpoints[endpoint], endpoints[other]), other)
                                for other in group if other // 2 != endpoint // 2]
                if alternatives:
                    distance, other = min(alternatives)
                    if distance <= CARRIAGEWAY_LIMIT_M:
                        links[tuple(sorted((endpoint, other)))] = distance

        adjacency = defaultdict(list)
        for segment_index, segment in enumerate(self.segments):
            connect(adjacency, 2 * segment_index, 2 * segment_index + 1, segment.length)
        for (a, b), length in links.items():
            connect(adjacency, a, b, length)

        components = {}
        segment_components = {}
        visited = set()
        for start in range(len(endpoints)):
            if start in visited:
                continue
            component_id = f"R{self.id}-{len(components) + 1}"
            pending = [start]
            component_segments = set()
            visited.add(start)
            while pending:
                node = pending.pop()
                component_segments.add(node // 2)
                for neighbor, _ in adjacency[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        pending.append(neighbor)
            components[component_id] = sorted(component_segments)
            for index in component_segments:
                segment_components[index] = component_id
        return links, components, segment_components


def shortest_anchor_paths(adjacency, source_nodes):
    distances = {}
    heap = []
    for position, rank in source_nodes:
        if position not in distances or (0.0, rank) < distances[position]:
            distances[position] = (0.0, rank)
            heapq.heappush(heap, (0.0, rank, position))
    while heap:
        distance, rank, position = heapq.heappop(heap)
        if distances[position] != (distance, rank):
            continue
        for neighbor, length in adjacency[position]:
            candidate = distance + length, rank
            if neighbor not in distances or candidate < distances[neighbor]:
                distances[neighbor] = candidate
                heapq.heappush(heap, (*candidate, neighbor))
    return distances


def interpolate_road(road, indices, references):
    """Calculer la partition exacte, même au milieu d’un segment cartographique."""
    adjacency = defaultdict(list)
    intervals = []
    anchors = defaultdict(list)
    source_nodes = []
    counts = range(2 * len(road.segments), 2 * len(road.segments) + len(references) + 1)
    new_node = iter(counts)
    indices_set = set(indices)
    for (a, b), length in road.links.items():
        if a // 2 in indices_set and b // 2 in indices_set:
            connect(adjacency, a, b, length)
    for rank, station in enumerate(references):
        anchors[station["road_segment_index"]].append((station["road_progress_m"], rank))

    for index in indices:
        segment = road.segments[index]
        first_node, last_node = 2 * index, 2 * index + 1
        marks = {0.0: first_node, segment.length: last_node}
        for along, rank in sorted(anchors.get(index, ())):
            along = min(segment.length, max(0, along))
            if along not in marks:
                marks[along] = next(new_node)
            source_nodes.append((marks[along], rank))
        sorted_marks = sorted(marks.items())
        for (start, a), (end, b) in zip(sorted_marks, sorted_marks[1:]):
            connect(adjacency, a, b, end - start)
            intervals.append((segment, a, b, start, end))

    result = defaultdict(list)
    distances = shortest_anchor_paths(adjacency, source_nodes)
    for segment, a, b, start, end in intervals:
        left, left_rank = distances[a]
        right, right_rank = distances[b]
        length = end - start
        threshold = max(0, min(length, (right + length - left) / 2))
        if left_rank == right_rank:
            farthest = min(left + threshold, right + length - threshold)
            result[left_rank].append((segment.between(start, end), length, farthest))
        else:
            if threshold > 1e-6:
                result[left_rank].append((segment.between(start, start + threshold), threshold, left + threshold))
            if length - threshold > 1e-6:
                result[right_rank].append((segment.between(start + threshold, end), length - threshold,
                                           right + length - threshold))
    return result


class RoadNetwork:
    def __init__(self, features, source=SOURCE):
        self.roads = [Road(feature) for feature in features if feature["properties"].get("layer") == "road"]
        self.source = source
        self.index = defaultdict(list)
        for road in self.roads:
            for i, segment in enumerate(road.segments):
                xs, ys = zip(*segment.metric)
                first_x, first_y = math.floor(min(xs) / INDEX_STEP_M), math.floor(min(ys) / INDEX_STEP_M)
                last_x, last_y = math.floor(max(xs) / INDEX_STEP_M), math.floor(max(ys) / INDEX_STEP_M)
                for x in range(first_x, last_x + 1):
                    for y in range(first_y, last_y + 1):
                        self.index[x, y].append((road, i))

    @classmethod
    def load(cls, path):
        path = Path(path)
        opener = gzip.open if path.suffix.lower() == ".gz" else open
        with opener(path, "rt", encoding="utf-8-sig") as stream:
            data = json.load(stream)
        return cls(data["features"], data.get("source", data.get("sources", {}).get("voirie", SOURCE)))

    def reference_for(self, station):
        x, y = metric_xy(station["lon"], station["lat"])
        name = f" {normalize(station.get('name'))} "
        first_x, first_y = math.floor((x - NAMED_LIMIT_M) / INDEX_STEP_M), math.floor((y - NAMED_LIMIT_M) / INDEX_STEP_M)
        last_x, last_y = math.floor((x + NAMED_LIMIT_M) / INDEX_STEP_M), math.floor((y + NAMED_LIMIT_M) / INDEX_STEP_M)
        options = []
        tested = set()
        for i in range(first_x, last_x + 1):
            for j in range(first_y, last_y + 1):
                for road, index in self.index.get((i, j), ()):
                    key = road.id, index
                    if key in tested:
                        continue
                    tested.add(key)
                    segment = road.segments[index]
                    named_match = road.matches_name(name)
                    if not (named_match or segment.major):
                        continue
                    distance, along = segment.project((x, y))
                    if distance <= (NAMED_LIMIT_M if named_match else MAJOR_LIMIT_M):
                        options.append((not named_match, distance, road.id, index, along, road))
        if not options:
            return {"road_id": None, "road_component_id": None, "road_name": None,
                    "road_distance_m": None, "road_association": None}
        proximity, distance, road_id, index, along, road = min(options)
        return {"road_id": road_id, "road_component_id": road.segment_components[index], "road_name": road.name,
                "road_distance_m": round(distance, 1),
                "road_association": "proximité d’un axe classé" if proximity else "nom concordant",
                "road_segment_index": index, "road_progress_m": along}

    def classify_stations(self, stations):
        return [{**station, **self.reference_for(station)} for station in stations]

    def build_layer(self, classified):
        by_component = defaultdict(list)
        for station in classified:
            component = station.get("road_component_id")
            if component and station.get("exclusion") is None and valid_value(station):
                by_component[component].append(station)
        features = []
        stats = {
            "named_road_groups": sum(road.named for road in self.roads), "road_groups": len(self.roads),
            "road_components": 0, "covered_road_components": 0, "multi_anchor_components": 0,
            "anchored_station_count": sum(len(group) for group in by_component.values()),
            "total_road_length_m": 0.0, "covered_road_length_m": 0.0,
        }
        for road in self.roads:
            for ordinal, (component_id, indices) in enumerate(road.components.items(), start=1):
                references = sorted(by_component.get(component_id, ()), key=lambda station: str(station["station_id"]))
                total_length = sum(road.segments[index].length for index in indices)
                stats["road_components"] += 1
                stats["total_road_length_m"] += total_length
                if references:
                    pieces = interpolate_road(road, indices, references)
                    stats["covered_road_components"] += 1
                    stats["multi_anchor_components"] += len(references) > 1
                    stats["covered_road_length_m"] += total_length
                else:
                    pieces = {None: [(road.segments[index].coordinates, road.segments[index].length, None)
                                     for index in indices]}
                features.extend(self.component_features(road, ordinal, component_id, references, pieces, total_length))

        stats["total_road_length_m"] = round(stats["total_road_length_m"])
        stats["covered_road_length_m"] = round(stats["covered_road_length_m"])
        return {"type": "FeatureCollection", "features": features, "source": self.source, "stats": stats}

    @staticmethod
    def component_features(road, ordinal, component_id, references, pieces, total_length):
        all_values = [station["pm25"] for station in references]
        zone_ids = [station["station_id"] for station in references]
        name = f"Zone routière · {road.name}"
        if len(road.components) > 1:
            name += f" · composante {ordinal}"
        shared = {"kind": "road", "zone_id": component_id, "zone_name": name, "road_id": road.id,
                  "road_component_id": component_id, "road_name": road.name,
                  "mean": statistics.fmean(all_values) if all_values else None,
                  "median": statistics.median(all_values) if all_values else None,
                  "station_count": len(references), "zone_anchor_ids": zone_ids,
                  "zone_length_m": round(total_length, 1), "major": bool(road.classes)}
        for rank, paths in sorted(pieces.items()):
            station = references[rank] if rank is not None else {}
            anchor_id = station.get("station_id")
            covered = anchor_id is not None
            subzone_name = f"{name} – capteur {anchor_id}" if covered else name
            distance = round(max(path[2] for path in paths), 1) if covered else None
            yield {"type": "Feature", "geometry": {"type": "MultiLineString", "coordinates": [path[0] for path in paths]},
                   "properties": {**shared, "subzone_id": f"{component_id}:{anchor_id}" if covered else component_id,
                                  "subzone_name": subzone_name, "anchor_id": anchor_id,
                                  "anchor_ids": [anchor_id] if covered else [], "pm25": station.get("pm25"),
                                  "coverage": "assumed" if covered else "uncovered",
                                  "road_association": station.get("road_association"),
                                  "road_distance_m": station.get("road_distance_m"),
                                  "max_anchor_distance_m": distance,
                                  "traced_length_m": round(sum(path[1] for path in paths), 1)}}
