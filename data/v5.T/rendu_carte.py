"""Composer la carte autonome V5 à partir de la carte versionnée et de sa surface."""

import base64
import gzip
import json
from pathlib import Path

from rendu import V2, V3, write_text_atomic


HERE = Path(__file__).resolve().parent

SURFACE_CONTROLS = '''<label><input id="show-surface" type="checkbox" checked> Surface lissée des PM2,5</label>
          <label><input id="show-zones" type="checkbox"> Contours des zones de référence</label>'''

SURFACE_READOUT = '''<output id="surface-readout" class="surface-readout" aria-label="Valeur à la coordonnée">
        Clique sur la carte pour lire la concentration à cet endroit.
      </output>'''

SURFACE_CSS = '''
.surface-readout { position: absolute; z-index: 630; top: 48px; right: 10px; max-width: min(320px, calc(100% - 62px));
  border: 1px solid #cbd8cf; border-radius: 8px; padding: 5px 8px; background: #fffffff0;
  color: #263b2e; font-size: .78rem; white-space: normal; pointer-events: none; }
'''

SURFACE_SELECTION = '''    if (selection.kind === "surface") {
      const {position, sample} = selection;
      const {anchor} = sample;
      return {title: "PM2,5 à cette coordonnée", value: pm(sample.value),
        summary: sample.protected ? "Mesure du capteur retenu le plus proche dans le périmètre protégé."
          : Number.isFinite(sample.value) ? "Estimation spatiale lissée à partir des sous-zones V4." : "Aucune donnée de référence suffisante à cet emplacement.",
        fields: [
          ["Latitude, longitude", `${coordinate.format(position.lat)}°, ${coordinate.format(position.lng)}°`],
          [sample.protected ? "Capteur de référence" : "Capteur dans la transition", anchor ? `Capteur ${anchor.id} · ${stationName(anchor.id)}` : null],
          ["Distance au capteur retenu le plus proche", Number.isFinite(sample.distance) ? distance(sample.distance) : null],
          ["Distance à la sous-zone chiffrée la plus proche", Number.isFinite(sample.sourceDistance) ? distance(sample.sourceDistance) : null],
        ]};
    }
'''

SURFACE_EVENTS = '''  const surfaceReadout = get("surface-readout");
  const surfaceHint = "Clique sur la carte pour lire la concentration à cet endroit.";
  let lastPosition;
  let readoutFrame;
  function updateSurfaceReadout() {
    readoutFrame = undefined;
    const sample = lastPosition && map.hasLayer(surfaceLayer) ? surfaceView.readAt(lastPosition) : null;
    surfaceReadout.textContent = sample
      ? `${pm(sample.value)}${sample.protected ? ` · capteur ${sample.anchor.id}` : ""} · ${coordinate.format(lastPosition.lat)}°, ${coordinate.format(lastPosition.lng)}°`
      : surfaceHint;
  }
  map.on("mousemove", event => {
    lastPosition = event.latlng;
    if (!readoutFrame) readoutFrame = requestAnimationFrame(updateSurfaceReadout);
  });
  map.on("mouseout", () => { lastPosition = null; updateSurfaceReadout(); });
  map.on("click", event => {
    if (!map.hasLayer(surfaceLayer)) return;
    const sample = surfaceView.readAt(event.latlng);
    if (sample) {
      lastPosition = event.latlng;
      updateSurfaceReadout();
      select({kind: "surface", position: event.latlng, sample});
    }
  });
  get("show-surface").addEventListener("change", event => {
    surfaceReadout.hidden = !event.target.checked;
    updateSurfaceReadout();
  });
'''


def insert_surface(template):
    """Conserver les couches interactives des versions précédentes dans le gabarit commun."""
    replacements = [
        ("#carte {", SURFACE_CSS + "#carte {"),
        ('<section class="section" aria-labelledby="affichage">',
         '<section class="section" id="zone-display" aria-labelledby="affichage" hidden>'),
        ('<h2 id="affichage">Affichage</h2>', '<h2 id="affichage">Zones de référence</h2>'),
        ('<div class="color-choice">', '<div class="color-choice" hidden>'),
        ('<label><input id="show-zones" type="checkbox" checked> Zones d’usage du sol</label>', SURFACE_CONTROLS),
        ('Opacité des zones</label>', 'Opacité de la surface</label>'),
        ('for="zone-opacity">47 %', 'for="zone-opacity">65 %'),
        ('type="range" min="0" max="100" value="47"', 'type="range" min="0" max="100" value="65"'),
        ('<div id="base-status"', SURFACE_READOUT + '\n      <div id="base-status"'),
        ('<p id="info-summary">Clique sur une zone, une route ou un capteur.</p>',
         '<p id="info-summary">Clique sur une coordonnée, une route ou un capteur.</p>'),
        ('async function startMap() {', (HERE / "surface_carte.js").read_text(encoding="utf-8") +
         '\nasync function startMap() {'),
        ('  pane("features", 385);', '  pane("surface", 340).style.pointerEvents = "none";\n  pane("features", 385);'),
        ('  const zoningStyle = feature => {',
         '  const surfaceView = createSurfaceView(data.surface, data.boundary, map, min, max, palette, containsPosition);\n'
         '  const surfaceLayer = surfaceView.layer.addTo(map);\n  const zoningStyle = feature => {'),
        ('fillOpacity: state.opacity * (byUsage ? 1 : Number.isFinite(value) ? assumed && !mixed ? .65 : 1 : .23),',
         'fillOpacity: 0.035,'),
        ('const subShapes = L.geoJSON(collection(data.zones), {renderer: featureRenderer, style: zoningStyle}).addTo(map);',
         'const subShapes = L.geoJSON(collection(data.zones), {renderer: featureRenderer, style: zoningStyle, bubblingMouseEvents: false});'),
        ('const baselineShapes = refined ? L.geoJSON(collection(data.baseline_zones), {renderer: featureRenderer, style: zoningStyle}) : null;',
         'const baselineShapes = refined ? L.geoJSON(collection(data.baseline_zones), {renderer: featureRenderer, style: zoningStyle, bubblingMouseEvents: false}) : null;'),
        ('const largeShapes = L.geoJSON(collection(data.large_zones), {renderer: featureRenderer, style: zoningStyle});',
         'const largeShapes = L.geoJSON(collection(data.large_zones), {renderer: featureRenderer, style: zoningStyle, bubblingMouseEvents: false});'),
        ('const roads = L.geoJSON(collection(data.roads), {renderer: featureRenderer, style: roadStyle}).addTo(map);',
         'const roads = L.geoJSON(collection(data.roads), {renderer: featureRenderer, style: roadStyle, bubblingMouseEvents: false}).addTo(map);'),
        ('{renderer: featureRenderer, radius: rejected ? 4.5 : 6,',
         '{renderer: featureRenderer, radius: rejected ? 4.5 : 6, bubblingMouseEvents: false,'),
        ('  function selectedInfo(selection) {\n', '  function selectedInfo(selection) {\n' + SURFACE_SELECTION),
        ('    const mixedZone = props.zone_route_interpolation;',
         '    const mixedZone = props.zone_route_interpolation;\n'
         '    const surfaceComparison = road ? null : surfaceView.readAt(selection.position);'),
        ('        ["Grande zone", zoneName(props)],',
         '        ["Surface V5 à cette coordonnée", surfaceComparison ? pm(surfaceComparison.value) : null],\n'
         '        ["Grande zone", zoneName(props)],'),
        ('["Quartier", "Usage du sol", "Capteur de la sous-zone", "Capteurs de la grande zone", "Distance au capteur à vol d’oiseau"]);',
         '["Quartier", "Usage du sol", "Capteur de la sous-zone", "Capteurs de la grande zone", '
         '"Distance au capteur à vol d’oiseau", "Latitude, longitude", "Capteur de référence", "Capteur dans la transition"]);'),
        ('  get("show-zones").addEventListener("change", updateZoneLayer);',
         '  get("show-zones").addEventListener("change", event => {\n'
         '    get("zone-display").hidden = !event.target.checked;\n'
         '    updateZoneLayer();\n'
         '  });\n' + SURFACE_EVENTS),
        ('const toggles = [["show-roads", roads],', 'const toggles = [["show-surface", surfaceLayer], ["show-roads", roads],'),
        ('      opacityFrame = undefined;\n      activeShapes().setStyle(zoningStyle);',
         '      opacityFrame = undefined;\n      surfaceLayer.setOpacity(state.opacity);'),
        ('get("mode-sub").textContent = "Sous-sous-zones";', 'get("mode-sub").textContent = "Sous-sous-zones V4";'),
        ('Les bordures de transition restent à ${distance(stats.raffinement_v4?.distance_protection_m)} ou plus d’un capteur retenu. '
         'Les données industrielles absentes ne contribuent pas au calcul.',
         'La surface lisse les concentrations des sous-zones V4. Dans un rayon de ${distance(data.surface.anchor_radius_m)} '
         'autour d’un capteur retenu, elle reprend la mesure du plus proche. Les valeurs routières sont consultables sur leur couche dédiée.'),
        ('Certaines tuiles du fond web sont indisponibles. Les zones et les capteurs restent accessibles.',
         'Certaines tuiles du fond web sont indisponibles. La surface, les routes et les capteurs restent accessibles.'),
    ]
    for original, replacement in replacements:
        if template.count(original) != 1:
            raise ValueError(f"Le gabarit de carte V3 a changé près de {original[:90]!r}.")
        template = template.replace(original, replacement)
    return template


def write_v5_map(data, map_path):
    vendor = V2 / "vendor"
    template = insert_surface((V3 / "carte_modele.html").read_text(encoding="utf-8"))
    license_text = (vendor / "leaflet.LICENSE").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    replacements = {
        "__VERSION_PM25__": "V5",
        "__DESCRIPTION_PM25__": "Concentrations continues de PM2,5",
        "__V22_LEAFLET_CSS__": (vendor / "leaflet.css").read_text(encoding="utf-8"),
        "__V22_LEAFLET_JS__": f"/*\n{license_text}\n*/\n" + (vendor / "leaflet.js").read_text(encoding="utf-8"),
        "__V22_DATA__": base64.b64encode(gzip.compress(payload, compresslevel=6, mtime=0)).decode("ascii"),
    }
    for token, value in replacements.items():
        template = template.replace(token, value)
    write_text_atomic(map_path, template)
