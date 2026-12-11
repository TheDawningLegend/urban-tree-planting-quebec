/* Interpolation d'affichage dans le même repère métrique que le modèle V5. */
function createSurfaceView(surface, boundary, map, min, max, palette, containsPosition) {
  const grid = surface.grid;
  const projection = surface.projection;
  const stations = surface.stations;
  const radius = surface.anchor_radius_m;
  const transition = surface.transition_m;
  const outer = radius + transition;
  const radiusSquared = (radius + 1e-7) ** 2;
  const outerSquared = outer * outer;
  const xMetres = lon => (lon - projection.origin_lon) * projection.x_m_per_deg;
  const yMetres = lat => (lat - projection.origin_lat) * projection.y_m_per_deg;
  const polygons = boundary.type === "MultiPolygon" ? boundary.coordinates : [boundary.coordinates];
  const municipalBounds = L.latLngBounds(polygons.flatMap(polygon => polygon[0].map(([lon, lat]) => [lat, lon])));

  function bilinear(values, x, y) {
    if (!values) return null;
    const column = (x - grid.xmin_m) / grid.step_m;
    const row = (y - grid.ymin_m) / grid.step_m;
    if (column < 0 || row < 0 || column > grid.width - 1 || row > grid.height - 1) return null;
    const left = Math.floor(column);
    const bottom = Math.floor(row);
    const right = Math.min(left + 1, grid.width - 1);
    const top = Math.min(bottom + 1, grid.height - 1);
    const u = column - left;
    const v = row - bottom;
    const a = values[bottom * grid.width + left];
    const b = values[bottom * grid.width + right];
    const c = values[top * grid.width + left];
    const d = values[top * grid.width + right];
    if (Number.isFinite(a) && Number.isFinite(b) && Number.isFinite(c) && Number.isFinite(d)) {
      return (1 - v) * (a * (1 - u) + b * u) + v * (c * (1 - u) + d * u);
    }
    let sum = 0;
    let weights = 0;
    for (const [value, weight] of [[a, (1 - u) * (1 - v)], [b, u * (1 - v)], [c, (1 - u) * v], [d, u * v]]) {
      if (Number.isFinite(value)) {
        sum += value * weight;
        weights += weight;
      }
    }
    return weights > 0 ? sum / weights : null;
  }

  function atMetric(x, y, candidates, details) {
    let anchor = null;
    let nearest = Infinity;
    let weightSum = 0;
    let weightedStations = 0;
    for (const station of candidates) {
      const dx = x - station.x_m;
      const dy = y - station.y_m;
      const squared = dx * dx + dy * dy;
      if (squared < nearest) {
        anchor = station;
        nearest = squared;
      }
      if (squared > radiusSquared && squared < outerSquared) {
        const t = (Math.sqrt(squared) - radius) / transition;
        const smooth = t * t * (3 - 2 * t);
        const weight = (1 - smooth) / Math.max(smooth, 1e-12);
        weightSum += weight;
        weightedStations += weight * station.pm25;
      }
    }
    const protectedPoint = nearest <= radiusSquared;
    const base = protectedPoint ? null : bilinear(grid.values, x, y);
    const value = protectedPoint ? anchor.pm25 : base === null ? null : (base + weightedStations) / (1 + weightSum);
    if (!details) return value;
    return {
      value,
      anchor: protectedPoint || weightSum > 0 ? anchor : null,
      distance: Math.sqrt(nearest),
      sourceDistance: bilinear(grid.source_distance_m, x, y),
      protected: protectedPoint,
    };
  }

  function contains(position) {
    return municipalBounds.contains(position) && containsPosition({geometry: boundary}, position);
  }

  function readAt(position) {
    if (!contains(position)) return null;
    return atMetric(xMetres(position.lng), yMetres(position.lat), stations, true);
  }

  const band = palette.map(value => value.slice(1).match(/../g).map(channel => parseInt(channel, 16)));
  const coordinatesByZoom = new Map();

  function boundaryPath(origin, zoom, scale) {
    if (!coordinatesByZoom.has(zoom)) {
      coordinatesByZoom.set(zoom, polygons.map(polygon => polygon.map(ring =>
        ring.map(([lon, lat]) => map.project([lat, lon], zoom)))));
    }
    const projected = coordinatesByZoom.get(zoom);
    const path = new Path2D();
    for (const polygon of projected) {
      for (const ring of polygon) {
        ring.forEach((point, index) => {
          const x = (point.x - origin.x) * scale;
          const y = (point.y - origin.y) * scale;
          if (index === 0) path.moveTo(x, y);
          else path.lineTo(x, y);
        });
        path.closePath();
      }
    }
    return path;
  }

  const resolution = 128;
  const layer = new (L.GridLayer.extend({
    createTile(coords) {
      const tile = document.createElement("canvas");
      tile.width = tile.height = resolution;
      const tileSize = this.getTileSize().x;
      const pitch = tileSize / resolution;
      const origin = L.point(coords.x * tileSize, coords.y * tileSize);
      const topLeft = map.unproject(origin, coords.z);
      const bottomRight = map.unproject(origin.add(L.point(tileSize, tileSize)), coords.z);
      if (!municipalBounds.intersects(L.latLngBounds(topLeft, bottomRight))) return tile;

      const west = xMetres(topLeft.lng);
      const east = xMetres(bottomRight.lng);
      const north = yMetres(topLeft.lat);
      const south = yMetres(bottomRight.lat);
      const candidates = stations.filter(station => station.x_m >= west - outer && station.x_m <= east + outer &&
        station.y_m >= south - outer && station.y_m <= north + outer);
      const pixels = document.createElement("canvas");
      pixels.width = pixels.height = resolution;
      const raster = pixels.getContext("2d");
      const image = raster.createImageData(resolution, resolution);
      for (let row = 0; row < resolution; row++) {
        const latitude = map.unproject(L.point(origin.x, origin.y + (row + .5) * pitch), coords.z).lat;
        const y = yMetres(latitude);
        for (let column = 0; column < resolution; column++) {
          const x = west + (east - west) * (column + .5) / resolution;
          const value = atMetric(x, y, candidates, false);
          if (!Number.isFinite(value)) continue;
          const level = Math.max(0, Math.min(1, (value - min) / (max - min))) * (band.length - 1);
          const index = Math.min(band.length - 2, Math.floor(level));
          const ratio = level - index;
          const start = (row * resolution + column) * 4;
          for (let channel = 0; channel < 3; channel++) {
            image.data[start + channel] = band[index][channel] +
              (band[index + 1][channel] - band[index][channel]) * ratio;
          }
          image.data[start + 3] = 255;
        }
      }
      raster.putImageData(image, 0, 0);
      const context = tile.getContext("2d");
      context.clip(boundaryPath(origin, coords.z, 1 / pitch), "evenodd");
      context.drawImage(pixels, 0, 0);
      return tile;
    },
  }))({pane: "surface", opacity: 0.65, bounds: municipalBounds, noWrap: true});

  return {layer, readAt};
}
