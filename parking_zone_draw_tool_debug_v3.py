"""
Debug local tool for drawing allowed parking zones on an existing Folium HTML map.

Usage from the project root:
    python parking_zone_draw_tool_debug_v3.py --map outputs/final_parking_map.html --out data/map/parking_allowed_zones.geojson

What it does:
1) Starts a local debug server.
2) Serves your existing final_parking_map.html with a small custom polygon tool injected.
3) Prints detailed CMD/Anaconda-console logs from the browser and from the server.
4) Saves drawn zones to GeoJSON.

No Leaflet.Draw dependency is used here. The tool uses plain Leaflet click handling,
so it is more robust than the previous versions.

GeoJSON coordinates are saved correctly as [longitude, latitude].
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import re
import threading
import time
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

EMPTY_GEOJSON: dict[str, Any] = {"type": "FeatureCollection", "features": []}

TOOL_JS = r'''
(function () {
  'use strict';

  var CFG = window.PZD_CONFIG || {};
  var mapVar = CFG.mapVar || null;
  var mapDivId = CFG.mapDivId || null;
  var toolReady = false;
  var mapObj = null;

  var drawing = false;
  var currentPoints = [];      // GeoJSON order: [[lon, lat], ...]
  var currentMarkers = [];
  var currentPolyline = null;
  var currentPreviewPolygon = null;
  var zonesLayer = null;
  var features = [];

  function now() {
    return new Date().toISOString();
  }

  function sendLog(level, message, extra) {
    var payload = {
      time: now(),
      level: level || 'info',
      message: message || '',
      extra: extra || null
    };

    try {
      var consoleFn = console.log;
      if (level === 'error') consoleFn = console.error;
      if (level === 'warn') consoleFn = console.warn;
      consoleFn.call(console, '[PZD]', payload.message, payload.extra || '');
    } catch (e) {}

    try {
      fetch('/__debug_log', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      }).catch(function () {});
    } catch (e) {}
  }

  window.addEventListener('error', function (ev) {
    sendLog('error', 'window.onerror: ' + ev.message, {
      filename: ev.filename,
      lineno: ev.lineno,
      colno: ev.colno,
      stack: ev.error && ev.error.stack ? ev.error.stack : null
    });
  });

  window.addEventListener('unhandledrejection', function (ev) {
    sendLog('error', 'unhandled promise rejection', {
      reason: String(ev.reason),
      stack: ev.reason && ev.reason.stack ? ev.reason.stack : null
    });
  });

  function setStatus(text) {
    var el = document.getElementById('pzd-status');
    if (el) el.textContent = text;
    sendLog('info', 'STATUS: ' + text);
  }

  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function injectCss() {
    if (document.getElementById('pzd-style')) return;
    var style = document.createElement('style');
    style.id = 'pzd-style';
    style.textContent = [
      '#pzd-panel {',
      '  position: fixed;',
      '  left: 12px;',
      '  top: 12px;',
      '  width: 330px;',
      '  z-index: 9999999;',
      '  background: #ffffff;',
      '  border: 1px solid #777;',
      '  border-radius: 8px;',
      '  box-shadow: 0 2px 12px rgba(0,0,0,0.30);',
      '  padding: 10px;',
      '  font-family: Arial, sans-serif;',
      '  font-size: 13px;',
      '  line-height: 1.35;',
      '}',
      '#pzd-panel b { font-size: 14px; }',
      '#pzd-panel button {',
      '  width: 100%;',
      '  margin-top: 6px;',
      '  padding: 7px 8px;',
      '  border: 1px solid #777;',
      '  border-radius: 5px;',
      '  background: #f5f5f5;',
      '  cursor: pointer;',
      '}',
      '#pzd-panel button:hover { background: #e8e8e8; }',
      '#pzd-panel button.primary { background: #e9ffe9; border-color: #118811; }',
      '#pzd-panel button.danger { background: #fff0f0; border-color: #bb3333; }',
      '#pzd-status {',
      '  margin-top: 8px;',
      '  padding: 6px;',
      '  background: #f7f7f7;',
      '  border: 1px solid #ddd;',
      '  border-radius: 5px;',
      '  white-space: pre-line;',
      '  font-size: 12px;',
      '  max-height: 130px;',
      '  overflow: auto;',
      '}',
      '#pzd-panel .hint { color: #444; font-size: 12px; margin-top: 4px; }'
    ].join('\n');
    document.head.appendChild(style);
  }

  function createPanel() {
    injectCss();
    if (document.getElementById('pzd-panel')) return;

    var panel = document.createElement('div');
    panel.id = 'pzd-panel';
    panel.innerHTML = [
      '<b>Parking zones GeoJSON tool</b>',
      '<div class="hint">Без Leaflet.Draw: нажимаешь кнопку, затем кликаешь по карте точками полигона.</div>',
      '<button id="pzd-start" class="primary">1. Начать полигон</button>',
      '<button id="pzd-finish">2. Закончить полигон</button>',
      '<button id="pzd-undo">Отменить последнюю точку</button>',
      '<button id="pzd-cancel">Отменить текущий полигон</button>',
      '<button id="pzd-save" class="primary">Сохранить GeoJSON в файл</button>',
      '<button id="pzd-download">Скачать GeoJSON через браузер</button>',
      '<button id="pzd-clear" class="danger">Очистить все зоны</button>',
      '<div id="pzd-status">Панель загружена. Жду карту...</div>'
    ].join('');
    document.body.appendChild(panel);
    sendLog('info', 'Panel created');
  }

  function isLeafletMap(obj) {
    return !!(obj && typeof obj.addLayer === 'function' && typeof obj.on === 'function' && typeof obj.latLngToLayerPoint === 'function');
  }

  function findMapObject() {
    if (mapVar && isLeafletMap(window[mapVar])) {
      return window[mapVar];
    }

    // Fallback: scan global variables that look like Folium map instances.
    for (var key in window) {
      try {
        var value = window[key];
        if (key.indexOf('map_') === 0 && isLeafletMap(value)) {
          sendLog('warn', 'Map found through fallback window scan', { key: key });
          return value;
        }
      } catch (e) {}
    }

    return null;
  }

  function geoToLatLngs(coords) {
    return coords.map(function (p) { return [p[1], p[0]]; });
  }

  function latLngToGeo(latlng) {
    return [Number(latlng.lng), Number(latlng.lat)];
  }

  function closeRing(coords) {
    if (coords.length < 1) return coords;
    var first = coords[0];
    var last = coords[coords.length - 1];
    if (first[0] !== last[0] || first[1] !== last[1]) {
      coords = coords.slice();
      coords.push([first[0], first[1]]);
    }
    return coords;
  }

  function featurePopupHtml(feature) {
    var props = feature.properties || {};
    return [
      '<b>Parking zone</b>',
      'name: ' + escapeHtml(props.name || 'parking_zone'),
      'side: ' + escapeHtml(props.side || 'any'),
      'buffer_m: ' + escapeHtml(props.buffer_m || 4)
    ].join('<br>');
  }

  function addFeatureToMap(feature, countInList) {
    if (!zonesLayer || !feature || !feature.geometry) return;
    var geom = feature.geometry;
    var layer = null;

    if (geom.type === 'Polygon') {
      var outer = geom.coordinates && geom.coordinates[0] ? geom.coordinates[0] : [];
      layer = L.polygon(geoToLatLngs(outer), {
        color: '#008800',
        weight: 2,
        fillColor: '#00ff00',
        fillOpacity: 0.18
      });
    } else if (geom.type === 'MultiPolygon') {
      var latLngPolys = [];
      for (var i = 0; i < geom.coordinates.length; i++) {
        var ring = geom.coordinates[i][0] || [];
        latLngPolys.push(geoToLatLngs(ring));
      }
      layer = L.polygon(latLngPolys, {
        color: '#008800',
        weight: 2,
        fillColor: '#00ff00',
        fillOpacity: 0.18
      });
    }

    if (layer) {
      layer.bindPopup(featurePopupHtml(feature));
      zonesLayer.addLayer(layer);
      if (countInList) features.push(feature);
    }
  }

  function redrawCurrentDraft() {
    if (!mapObj) return;

    currentMarkers.forEach(function (m) { mapObj.removeLayer(m); });
    currentMarkers = [];

    if (currentPolyline) {
      mapObj.removeLayer(currentPolyline);
      currentPolyline = null;
    }
    if (currentPreviewPolygon) {
      mapObj.removeLayer(currentPreviewPolygon);
      currentPreviewPolygon = null;
    }

    var latlngs = geoToLatLngs(currentPoints);
    for (var i = 0; i < latlngs.length; i++) {
      var marker = L.circleMarker(latlngs[i], {
        radius: 4,
        color: '#0033cc',
        weight: 2,
        fillColor: '#00ccff',
        fillOpacity: 0.9
      }).addTo(mapObj);
      marker.bindTooltip(String(i + 1), { permanent: false });
      currentMarkers.push(marker);
    }

    if (latlngs.length >= 2) {
      currentPolyline = L.polyline(latlngs, { color: '#0033cc', weight: 3 }).addTo(mapObj);
    }
    if (latlngs.length >= 3) {
      currentPreviewPolygon = L.polygon(latlngs, {
        color: '#0033cc',
        weight: 2,
        fillColor: '#00ccff',
        fillOpacity: 0.12
      }).addTo(mapObj);
    }
  }

  function clearDraft() {
    currentPoints = [];
    redrawCurrentDraft();
    if (mapObj && mapObj.getContainer) mapObj.getContainer().style.cursor = '';
    drawing = false;
  }

  function startPolygon() {
    if (!toolReady || !mapObj) {
      setStatus('Карта ещё не готова. Подожди пару секунд.');
      return;
    }
    clearDraft();
    drawing = true;
    mapObj.getContainer().style.cursor = 'crosshair';
    setStatus('Режим рисования включён.\nКликай по карте точками полигона.\nКогда закончишь — нажми "Закончить полигон".');
  }

  function finishPolygon() {
    if (!drawing && currentPoints.length === 0) {
      setStatus('Нет текущего полигона. Сначала нажми "Начать полигон".');
      return;
    }
    if (currentPoints.length < 3) {
      setStatus('Для полигона нужно минимум 3 точки. Сейчас точек: ' + currentPoints.length);
      return;
    }

    var name = prompt('Название зоны:', 'parking_zone_' + String(features.length + 1).padStart(2, '0')) || ('parking_zone_' + (features.length + 1));
    var side = prompt('Сторона зоны: left / right / any', 'any') || 'any';
    side = String(side).trim().toLowerCase();
    if (['left', 'right', 'any'].indexOf(side) === -1) side = 'any';

    var bufferText = prompt('Буфер в метрах для проверки попадания точки:', '4') || '4';
    var bufferM = Number(String(bufferText).replace(',', '.'));
    if (isNaN(bufferM)) bufferM = 4;

    var ring = closeRing(currentPoints);
    var feature = {
      type: 'Feature',
      properties: {
        name: name,
        side: side,
        buffer_m: bufferM
      },
      geometry: {
        type: 'Polygon',
        coordinates: [ring]
      }
    };

    addFeatureToMap(feature, true);
    clearDraft();
    setStatus('Зона добавлена. Всего зон: ' + features.length + '\nТеперь можно нарисовать ещё одну или нажать "Сохранить GeoJSON".');
  }

  function undoPoint() {
    if (currentPoints.length === 0) {
      setStatus('Нет точек для отмены.');
      return;
    }
    currentPoints.pop();
    redrawCurrentDraft();
    setStatus('Последняя точка отменена. Точек осталось: ' + currentPoints.length);
  }

  function onMapClick(e) {
    if (!drawing) return;
    currentPoints.push(latLngToGeo(e.latlng));
    redrawCurrentDraft();
    setStatus('Добавлена точка #' + currentPoints.length + '\nlat=' + e.latlng.lat.toFixed(7) + ', lon=' + e.latlng.lng.toFixed(7));
    sendLog('info', 'Point added', { index: currentPoints.length, lat: e.latlng.lat, lon: e.latlng.lng });
  }

  function makeFeatureCollection() {
    return {
      type: 'FeatureCollection',
      features: features
    };
  }

  function saveGeoJSON() {
    var data = makeFeatureCollection();
    setStatus('Сохраняю GeoJSON... Зон: ' + data.features.length);
    sendLog('info', 'Saving GeoJSON', { features: data.features.length });

    fetch('/__save_geojson', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data, null, 2)
    })
      .then(function (resp) { return resp.json(); })
      .then(function (result) {
        if (result.ok) {
          setStatus('Сохранено успешно.\nФайл: ' + result.path + '\nЗон: ' + data.features.length);
        } else {
          setStatus('Ошибка сохранения: ' + result.error);
          sendLog('error', 'Save failed', result);
        }
      })
      .catch(function (err) {
        setStatus('Ошибка fetch при сохранении: ' + String(err));
        sendLog('error', 'Save fetch error', { error: String(err), stack: err && err.stack ? err.stack : null });
      });
  }

  function downloadGeoJSON() {
    var text = JSON.stringify(makeFeatureCollection(), null, 2);
    var blob = new Blob([text], { type: 'application/geo+json;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'parking_allowed_zones.geojson';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    setStatus('GeoJSON скачан через браузер. Зон: ' + features.length);
  }

  function clearAllZones() {
    if (!confirm('Удалить все зоны на карте и из текущего GeoJSON?')) return;
    features = [];
    if (zonesLayer) zonesLayer.clearLayers();
    clearDraft();
    setStatus('Все зоны очищены. Нажми "Сохранить GeoJSON", чтобы записать пустой файл.');
    sendLog('warn', 'All zones cleared');
  }

  function loadExistingZones() {
    fetch('/__existing_geojson')
      .then(function (resp) { return resp.json(); })
      .then(function (data) {
        if (!data || data.type !== 'FeatureCollection' || !Array.isArray(data.features)) {
          setStatus('Готово. Существующий GeoJSON не найден или пустой. Можно рисовать зоны.');
          return;
        }
        features = [];
        zonesLayer.clearLayers();
        for (var i = 0; i < data.features.length; i++) {
          addFeatureToMap(data.features[i], true);
        }
        setStatus('Готово. Загружено существующих зон: ' + features.length + '\nМожно добавить новые зоны или сохранить файл.');
        sendLog('info', 'Existing GeoJSON loaded', { features: features.length });
      })
      .catch(function (err) {
        setStatus('Готово. Существующих зон нет, можно рисовать новые.');
        sendLog('warn', 'Existing GeoJSON load failed', { error: String(err) });
      });
  }

  function attachButtons() {
    document.getElementById('pzd-start').onclick = startPolygon;
    document.getElementById('pzd-finish').onclick = finishPolygon;
    document.getElementById('pzd-undo').onclick = undoPoint;
    document.getElementById('pzd-cancel').onclick = function () {
      clearDraft();
      setStatus('Текущий полигон отменён.');
    };
    document.getElementById('pzd-save').onclick = saveGeoJSON;
    document.getElementById('pzd-download').onclick = downloadGeoJSON;
    document.getElementById('pzd-clear').onclick = clearAllZones;
  }

  function initTool(foundMap) {
    if (toolReady) return;
    mapObj = foundMap;
    zonesLayer = L.layerGroup().addTo(mapObj);
    mapObj.on('click', onMapClick);
    attachButtons();
    toolReady = true;
    sendLog('info', 'Tool initialized', { mapVar: mapVar, mapDivId: mapDivId });
    loadExistingZones();
  }

  function waitForMap(attempt) {
    createPanel();

    if (typeof L === 'undefined') {
      setStatus('Leaflet ещё не загружен. Попытка: ' + attempt);
      sendLog('warn', 'Leaflet is undefined', { attempt: attempt });
    } else {
      var foundMap = findMapObject();
      if (foundMap) {
        initTool(foundMap);
        return;
      }
      if (attempt === 1 || attempt % 10 === 0) {
        sendLog('warn', 'Map object not ready yet', {
          attempt: attempt,
          configuredMapVar: mapVar,
          typeofConfigured: mapVar ? typeof window[mapVar] : null,
          configuredValueLooksLikeMap: mapVar ? isLeafletMap(window[mapVar]) : false
        });
      }
      setStatus('Жду объект Folium/Leaflet карты...\nmapVar=' + mapVar + '\nПопытка: ' + attempt);
    }

    if (attempt >= 120) {
      setStatus('Не удалось найти Leaflet-карту.\nПосмотри CMD: там будут debug-логи.\nВероятно, карта создана не Folium или имя map-переменной не найдено.');
      sendLog('error', 'Failed to initialize map after many attempts', { attempts: attempt, config: CFG });
      return;
    }

    setTimeout(function () { waitForMap(attempt + 1); }, 250);
  }

  sendLog('info', 'External JS loaded', CFG);

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', function () { waitForMap(1); });
  } else {
    waitForMap(1);
  }
})();
//# sourceURL=parking_zone_tool_debug_v3.js
'''


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def find_folium_map_candidates(html: str) -> tuple[list[str], list[str]]:
    var_candidates = re.findall(r"\bvar\s+(map_[A-Za-z0-9_]+)\s*=\s*L\.map\s*\(", html)
    # Folium usually creates: <div class="folium-map" id="map_xxx" ></div>
    div_candidates = re.findall(r'id=["\'](map_[A-Za-z0-9_]+)["\']', html)
    # Keep order but remove duplicates.
    var_candidates = list(dict.fromkeys(var_candidates))
    div_candidates = list(dict.fromkeys(div_candidates))
    return var_candidates, div_candidates


def inject_tool(html: str, map_var: str | None, map_div_id: str | None) -> str:
    config = {
        "mapVar": map_var,
        "mapDivId": map_div_id,
        "tool": "parking_zone_draw_tool_debug_v3",
        "startedAt": datetime.now().isoformat(timespec="seconds"),
    }
    block = (
        "\n<!-- Parking Zone Draw Tool Debug v3 -->\n"
        "<script>\n"
        f"window.PZD_CONFIG = {json.dumps(config, ensure_ascii=False)};\n"
        "</script>\n"
        "<script src=\"/__parking_zone_tool.js?v=3\"></script>\n"
        "<!-- /Parking Zone Draw Tool Debug v3 -->\n"
    )

    lower = html.lower()
    # Inject at the very end, after Folium scripts. If </html> exists, append after it on purpose:
    # browsers still execute it, and it avoids being inserted before Folium initializes the map.
    if "</html>" in lower:
        return html + block
    return html + "\n" + block


class DebugParkingZoneHandler(BaseHTTPRequestHandler):
    html_text: str = ""
    map_dir: Path = Path(".")
    output_geojson_path: Path = Path("parking_allowed_zones.geojson")

    def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if status != 204:
            self.wfile.write(data)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        payload = json.dumps(obj, ensure_ascii=False, indent=2).encode("utf-8")
        self._send_bytes(payload, "application/json; charset=utf-8", status=status)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        log(f"GET {self.path}")

        if path in ("/", "/map", "/index.html"):
            self._send_bytes(self.html_text.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/__parking_zone_tool.js":
            self._send_bytes(TOOL_JS.encode("utf-8"), "application/javascript; charset=utf-8")
            return

        if path == "/__existing_geojson":
            if self.output_geojson_path.exists():
                try:
                    data = json.loads(self.output_geojson_path.read_text(encoding="utf-8"))
                    self._send_json(data)
                except Exception as exc:
                    log(f"Existing GeoJSON read error: {exc}")
                    self._send_json(EMPTY_GEOJSON)
            else:
                self._send_json(EMPTY_GEOJSON)
            return

        if path == "/favicon.ico":
            self._send_bytes(b"", "image/x-icon", status=204)
            return

        # Fallback for local assets referenced by the original HTML, if any.
        requested = unquote(path.lstrip("/"))
        if requested:
            local_path = (self.map_dir / requested).resolve()
            try:
                local_path.relative_to(self.map_dir.resolve())
                if local_path.exists() and local_path.is_file():
                    ctype = mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
                    self._send_bytes(local_path.read_bytes(), ctype)
                    return
            except Exception:
                pass

        self._send_json({"ok": False, "error": "not found", "path": path}, status=404)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length)
            raw_text = raw_bytes.decode("utf-8", errors="replace")
        except Exception:
            raw_text = ""

        if path == "/__debug_log":
            try:
                data = json.loads(raw_text) if raw_text else {}
            except Exception:
                data = {"raw": raw_text}
            level = str(data.get("level", "info")).upper()
            message = str(data.get("message", ""))
            extra = data.get("extra")
            if extra is not None:
                log(f"BROWSER {level}: {message} | extra={json.dumps(extra, ensure_ascii=False)[:1000]}")
            else:
                log(f"BROWSER {level}: {message}")
            self._send_json({"ok": True})
            return

        if path == "/__save_geojson":
            log(f"POST save GeoJSON: {len(raw_text)} chars")
            try:
                data = json.loads(raw_text)
                if data.get("type") != "FeatureCollection" or not isinstance(data.get("features"), list):
                    raise ValueError("Expected GeoJSON FeatureCollection with features list")

                self.output_geojson_path.parent.mkdir(parents=True, exist_ok=True)
                self.output_geojson_path.write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                log(f"SAVED GeoJSON: {self.output_geojson_path.resolve()} | features={len(data.get('features', []))}")
                self._send_json({
                    "ok": True,
                    "path": str(self.output_geojson_path.resolve()),
                    "features": len(data.get("features", [])),
                })
            except Exception as exc:
                log("SAVE ERROR:\n" + traceback.format_exc())
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        self._send_json({"ok": False, "error": "not found", "path": path}, status=404)

    def log_message(self, fmt: str, *args: Any) -> None:
        # We already print explicit debug logs above.
        return


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw parking zones on a Folium map and save them to GeoJSON with CMD debug logs."
    )
    parser.add_argument("--map", required=True, help="Path to final_parking_map.html")
    parser.add_argument("--out", default="data/map/parking_allowed_zones.geojson", help="Output GeoJSON path")
    parser.add_argument("--host", default="127.0.0.1", help="Local server host")
    parser.add_argument("--port", type=int, default=8765, help="Local server port")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    map_path = Path(args.map).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()

    log("=== Parking Zone Draw Tool DEBUG v3 ===")
    log(f"Python file: {Path(__file__).resolve()}")
    log(f"Map path:    {map_path}")
    log(f"Output path: {out_path}")
    log(f"Host/port:   {args.host}:{args.port}")

    if not map_path.exists():
        raise FileNotFoundError(f"Map file not found: {map_path}")

    html = map_path.read_text(encoding="utf-8", errors="ignore")
    log(f"Loaded HTML: {len(html)} chars")

    var_candidates, div_candidates = find_folium_map_candidates(html)
    log(f"Folium map variable candidates: {var_candidates if var_candidates else 'NOT FOUND'}")
    log(f"Map div id candidates:          {div_candidates if div_candidates else 'NOT FOUND'}")

    map_var = var_candidates[0] if var_candidates else None
    map_div_id = div_candidates[0] if div_candidates else map_var

    if map_var is None:
        log("WARNING: map variable was not found by regex. Browser fallback scan will try to find it.")

    injected_html = inject_tool(html, map_var, map_div_id)
    log(f"Injected HTML size: {len(injected_html)} chars")

    DebugParkingZoneHandler.html_text = injected_html
    DebugParkingZoneHandler.map_dir = map_path.parent
    DebugParkingZoneHandler.output_geojson_path = out_path

    try:
      server = ThreadingHTTPServer((args.host, args.port), DebugParkingZoneHandler)
    except OSError as exc:
      log(f"ERROR: cannot start server on {args.host}:{args.port}: {exc}")
      log("Try another port, for example: --port 8766")
      raise

    url = f"http://{args.host}:{args.port}/?nocache={int(time.time())}"
    log(f"Open URL: {url}")
    log("How to use: button 'Начать полигон' -> click points on map -> 'Закончить полигон' -> 'Сохранить GeoJSON'.")
    log("All browser debug messages will be printed here in CMD/Anaconda.")
    log("Press Ctrl+C to stop the tool.")

    if not args.no_browser:
        threading.Thread(target=lambda: (time.sleep(0.8), webbrowser.open(url)), daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("Stopped by Ctrl+C.")
    finally:
        server.server_close()
        log("Server closed.")


if __name__ == "__main__":
    main()
