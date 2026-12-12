"""
Builds final_parking_map.html from JSON DB and GPS telemetry.

Input:
- data/json_db/parking_detections.json
- data/telemetry/gps*.csv

Output:
- outputs/final_parking_map.html
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import folium
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN


# ======================================================================
#                         GLOBAL SETTINGS
# ======================================================================

ROOT_DIR = Path(__file__).resolve().parent
JSON_DB_PATH = ROOT_DIR / "data" / "json_db" / "parking_detections.json"
TELEMETRY_DIR = ROOT_DIR / "data" / "telemetry"
OUTPUT_MAP_PATH = ROOT_DIR / "outputs" / "final_parking_map.html"

# Geographic bounds from the original project / task
LAT_MIN, LAT_MAX = 59.915973, 59.925523
LON_MIN, LON_MAX = 30.350783, 30.357227

AVG_CAR_LEN = 4.5
HALF_CAR = AVG_CAR_LEN / 2.0
REQUIRED_GAP = 6.0
SIDE_OFFSET_METERS = 4.8
EARTH_RADIUS_M = 6371000.0
METERS_PER_DEGREE = 111132.0

# Close detections on the map are merged into one parked-car cluster.
CLUSTER_EPS_METERS = 3.5
CLUSTER_MIN_SAMPLES = 1

# Additional track-level sanity check. A real parked car should not have a long GPS trail.
MAP_MIN_OBJECT_OBSERVATIONS = 2
MAP_MAX_OBJECT_SPAN_M = 28.0

# Heavy traffic events are drawn as orange "unknown/occluded" curb segments.
DRAW_TRAFFIC_UNKNOWN_ZONES = True
UNKNOWN_HALF_LENGTH_METERS = 14.0

MAP_TILES = "cartodbpositron"
MAP_ZOOM_START = 18
# False reproduces the original script: GPS trajectory is clipped only by latitude.
# Set True if you want to also clip by LON_MIN/LON_MAX.
FILTER_GPS_BY_LONGITUDE = False

# GeoJSON parking zones filter.
# If enabled, final parked-car markers are drawn only when their FINAL MAP POSITION
# lies inside a user-drawn parking polygon. This uses the same marker coordinate that
# build_map.py draws on the map (curb_pos), not the raw projected detection point.
USE_PARKING_ZONE_FILTER = True
DRAW_PARKING_ALLOWED_ZONES = True
PARKING_ZONES_PATH = ROOT_DIR / "data" / "map" / "parking_allowed_zones.geojson"
PARKING_ZONES_FALLBACK_PATHS = [
    ROOT_DIR / "parking_allowed_zones.geojson",
    ROOT_DIR / "outputs" / "parking_allowed_zones.geojson",
]

# By default side is NOT enforced, because the polygon location itself is already
# the strongest check. You can set this True later if you want left/right zones to
# accept only matching left/right detections.
PARKING_ZONE_REQUIRE_SIDE_MATCH = False

# Debug log for checking why markers were accepted/rejected by GeoJSON filtering.
DEBUG_PARKING_ZONE_FILTER = True
PARKING_ZONE_DEBUG_LOG_PATH = ROOT_DIR / "outputs" / "parking_zone_filter_debug.log"

# Optional visual diagnostics. Keep False for final maps. Set True only when you want
# rejected clusters to appear as small red markers for debugging.
DRAW_REJECTED_PARKING_CANDIDATES_DEBUG = False


# ======================================================================
#                         GEOMETRY HELPERS
# ======================================================================


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(float(lat1)), math.radians(float(lat2))
    dphi = math.radians(float(lat2) - float(lat1))
    dlam = math.radians(float(lon2) - float(lon1))
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * math.asin(math.sqrt(max(0.0, a)))


def get_curb_pt(t_lat: float, t_lon: float, t_yaw: float, side: str) -> Tuple[float, float]:
    angle = float(t_yaw) + (math.pi / 2.0 if side == "right" else -math.pi / 2.0)
    dist_lat = (SIDE_OFFSET_METERS / METERS_PER_DEGREE) * math.cos(angle)
    dist_lon = (SIDE_OFFSET_METERS / (METERS_PER_DEGREE * math.cos(math.radians(float(t_lat))))) * math.sin(angle)
    return float(t_lat) + dist_lat, float(t_lon) + dist_lon


def find_index_at_dist(path: np.ndarray, start_idx: int, target_dist: float, direction: int = 1) -> int:
    curr_dist = 0.0
    curr_idx = int(start_idx)
    while 0 <= curr_idx + direction < len(path):
        p1 = path[curr_idx]
        p2 = path[curr_idx + direction]
        curr_dist += haversine(p1[0], p1[1], p2[0], p2[1])
        curr_idx += direction
        if curr_dist >= target_dist:
            return curr_idx
    return curr_idx


def geo_span_m(df: pd.DataFrame) -> float:
    if len(df) < 2:
        return 0.0
    coords = df[["latitude", "longitude"]].values.astype(float)
    max_span = 0.0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            max_span = max(max_span, haversine(coords[i][0], coords[i][1], coords[j][0], coords[j][1]))
    return float(max_span)


def nearest_path_index(tram_path: np.ndarray, lat: float, lon: float) -> int:
    dists_sq = np.sum((tram_path[:, :2] - np.array([float(lat), float(lon)])) ** 2, axis=1)
    return int(np.argmin(dists_sq))


# ======================================================================
#                         LOADERS
# ======================================================================



# ======================================================================
#                         PARKING ZONES / DEBUG
# ======================================================================


def reset_debug_log() -> None:
    if not DEBUG_PARKING_ZONE_FILTER:
        return
    PARKING_ZONE_DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARKING_ZONE_DEBUG_LOG_PATH.write_text("", encoding="utf-8")


def debug_log(message: str) -> None:
    if not DEBUG_PARKING_ZONE_FILTER:
        return
    PARKING_ZONE_DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PARKING_ZONE_DEBUG_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(str(message) + "\n")


def resolve_parking_zones_path() -> Optional[Path]:
    candidates = [PARKING_ZONES_PATH] + list(PARKING_ZONES_FALLBACK_PATHS)
    for path in candidates:
        if Path(path).exists():
            return Path(path)
    return None


def geo_to_xy_m(lat: float, lon: float, ref_lat: float, ref_lon: float) -> Tuple[float, float]:
    x = (float(lon) - float(ref_lon)) * METERS_PER_DEGREE * math.cos(math.radians(float(ref_lat)))
    y = (float(lat) - float(ref_lat)) * METERS_PER_DEGREE
    return float(x), float(y)


def point_to_segment_distance_m(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx = bx - ax
    vy = by - ay
    wx = px - ax
    wy = py - ay
    seg_len_sq = vx * vx + vy * vy
    if seg_len_sq <= 1e-12:
        return math.sqrt((px - ax) ** 2 + (py - ay) ** 2)
    t = max(0.0, min(1.0, (wx * vx + wy * vy) / seg_len_sq))
    proj_x = ax + t * vx
    proj_y = ay + t * vy
    return math.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)


def point_in_ring_xy(px: float, py: float, ring_xy: List[Tuple[float, float]]) -> bool:
    # Ray casting. Coordinates are local meters, so this is stable for small city areas.
    inside = False
    n = len(ring_xy)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring_xy[i]
        xj, yj = ring_xy[j]
        intersects = ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def min_distance_to_ring_m(px: float, py: float, ring_xy: List[Tuple[float, float]]) -> float:
    if len(ring_xy) < 2:
        return float("inf")
    best = float("inf")
    for i in range(len(ring_xy)):
        ax, ay = ring_xy[i]
        bx, by = ring_xy[(i + 1) % len(ring_xy)]
        best = min(best, point_to_segment_distance_m(px, py, ax, ay, bx, by))
    return float(best)


def ring_lonlat_to_xy(
    ring_lonlat: List[List[float]],
    ref_lat: float,
    ref_lon: float,
) -> List[Tuple[float, float]]:
    ring_xy: List[Tuple[float, float]] = []
    for coord in ring_lonlat:
        if len(coord) < 2:
            continue
        lon, lat = float(coord[0]), float(coord[1])
        ring_xy.append(geo_to_xy_m(lat, lon, ref_lat, ref_lon))
    # GeoJSON usually repeats the first point as the last point. Remove it to avoid
    # a zero-length closing segment; the helper functions close the ring themselves.
    if len(ring_xy) >= 2:
        if abs(ring_xy[0][0] - ring_xy[-1][0]) < 1e-9 and abs(ring_xy[0][1] - ring_xy[-1][1]) < 1e-9:
            ring_xy = ring_xy[:-1]
    return ring_xy


def extract_parking_zone_polygons(feature: Dict[str, Any]) -> List[List[List[List[float]]]]:
    """
    Returns a list of polygons, where each polygon is a list of rings.
    Each ring contains GeoJSON [lon, lat] coordinates.
    """
    geometry = feature.get("geometry", {}) or {}
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates", [])

    if geom_type == "Polygon":
        return [coords]
    if geom_type == "MultiPolygon":
        return list(coords)
    return []


def load_parking_zones() -> Tuple[Optional[Path], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if not USE_PARKING_ZONE_FILTER and not DRAW_PARKING_ALLOWED_ZONES:
        return None, [], None

    path = resolve_parking_zones_path()
    if path is None:
        debug_log("PARKING_ZONES: file not found. Filtering will be disabled; old map behavior is preserved.")
        return None, [], None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        debug_log(f"PARKING_ZONES: could not read {path}: {exc}. Filtering will be disabled.")
        return path, [], None

    if data.get("type") == "FeatureCollection":
        features = data.get("features", [])
    elif data.get("type") == "Feature":
        features = [data]
    else:
        features = [{"type": "Feature", "properties": {}, "geometry": data}]

    zones: List[Dict[str, Any]] = []
    for i, feature in enumerate(features):
        props = feature.get("properties", {}) or {}
        polygons = extract_parking_zone_polygons(feature)
        if not polygons:
            debug_log(f"PARKING_ZONES: skip feature #{i}: unsupported or empty geometry")
            continue
        zone = {
            "index": i,
            "name": str(props.get("name", f"parking_zone_{i + 1:02d}")),
            "side": str(props.get("side", "any")).lower(),
            "buffer_m": float(props.get("buffer_m", 0.0) or 0.0),
            "polygons": polygons,
        }
        zones.append(zone)

    debug_log(f"PARKING_ZONES: loaded {len(zones)} usable zone(s) from {path}")
    for zone in zones:
        lats: List[float] = []
        lons: List[float] = []
        for polygon in zone["polygons"]:
            for ring in polygon[:1]:
                for coord in ring:
                    if len(coord) >= 2:
                        lons.append(float(coord[0]))
                        lats.append(float(coord[1]))
        if lats and lons:
            debug_log(
                "PARKING_ZONE_DETAIL: "
                f"name={zone['name']}, side={zone['side']}, buffer_m={zone['buffer_m']}, "
                f"lat=[{min(lats):.8f}, {max(lats):.8f}], lon=[{min(lons):.8f}, {max(lons):.8f}]"
            )

    return path, zones, data


def point_in_parking_zones(
    lat: float,
    lon: float,
    side: str,
    zones: List[Dict[str, Any]],
    ref_lat: float,
    ref_lon: float,
) -> Tuple[bool, str, Optional[str], float]:
    """
    Checks whether a final map marker coordinate lies inside/near a parking zone.
    Returns: allowed, reason, zone_name, nearest_distance_m.
    """
    if not USE_PARKING_ZONE_FILTER:
        return True, "parking_zone_filter_disabled", None, 0.0
    if not zones:
        # Important: if the file is missing/broken, do NOT delete all markers silently.
        return True, "no_parking_zones_loaded_filter_skipped", None, 0.0

    px, py = geo_to_xy_m(lat, lon, ref_lat, ref_lon)
    point_side = str(side).lower()
    nearest_dist_m = float("inf")
    nearest_zone_name: Optional[str] = None
    nearest_zone_side = "any"

    for zone in zones:
        zone_side = str(zone.get("side", "any")).lower()
        if PARKING_ZONE_REQUIRE_SIDE_MATCH and zone_side not in ("any", point_side):
            continue

        buffer_m = float(zone.get("buffer_m", 0.0) or 0.0)
        for polygon in zone["polygons"]:
            if not polygon:
                continue

            outer_ring_xy = ring_lonlat_to_xy(polygon[0], ref_lat, ref_lon)
            if len(outer_ring_xy) < 3:
                continue

            inside_outer = point_in_ring_xy(px, py, outer_ring_xy)
            dist_to_outer = min_distance_to_ring_m(px, py, outer_ring_xy)

            if dist_to_outer < nearest_dist_m:
                nearest_dist_m = dist_to_outer
                nearest_zone_name = str(zone.get("name", "parking_zone"))
                nearest_zone_side = zone_side

            # Holes are rare for hand-drawn zones, but this keeps Polygon semantics reasonable.
            inside_hole = False
            for hole in polygon[1:]:
                hole_xy = ring_lonlat_to_xy(hole, ref_lat, ref_lon)
                if len(hole_xy) >= 3 and point_in_ring_xy(px, py, hole_xy):
                    inside_hole = True
                    break

            if inside_outer and not inside_hole:
                return True, f"inside_zone:{zone.get('name', 'parking_zone')}", str(zone.get("name", "parking_zone")), 0.0

            if dist_to_outer <= buffer_m:
                return (
                    True,
                    f"near_zone_with_buffer:{zone.get('name', 'parking_zone')}:dist={dist_to_outer:.2f}m:buffer={buffer_m:.2f}m",
                    str(zone.get("name", "parking_zone")),
                    float(dist_to_outer),
                )

    if nearest_zone_name is None:
        return False, "outside_allowed_parking_zones:no_matching_side_or_no_valid_polygons", None, float("inf")
    return (
        False,
        f"outside_allowed_parking_zones:nearest={nearest_zone_name}:nearest_side={nearest_zone_side}:dist={nearest_dist_m:.2f}m",
        nearest_zone_name,
        float(nearest_dist_m),
    )


def add_parking_zones_to_map(m: folium.Map, zones_geojson: Optional[Dict[str, Any]], zones_path: Optional[Path]) -> None:
    if not DRAW_PARKING_ALLOWED_ZONES or zones_geojson is None:
        return

    def style_function(feature: Dict[str, Any]) -> Dict[str, Any]:
        side = str((feature.get("properties", {}) or {}).get("side", "any")).lower()
        if side == "left":
            color = "#00aa00"
            fill = "#66ff66"
        elif side == "right":
            color = "#0066cc"
            fill = "#66b3ff"
        else:
            color = "#008800"
            fill = "#66ff66"
        return {
            "color": color,
            "weight": 2,
            "fillColor": fill,
            "fillOpacity": 0.22,
        }

    tooltip_fields = []
    tooltip_aliases = []
    # Folium requires all listed fields to exist in every feature. Your tool creates these,
    # but keep this guarded to avoid breaking on hand-edited GeoJSON.
    try:
        features = zones_geojson.get("features", []) if isinstance(zones_geojson, dict) else []
        if features:
            common_keys = set((features[0].get("properties", {}) or {}).keys())
            for feature in features[1:]:
                common_keys &= set((feature.get("properties", {}) or {}).keys())
            for key, alias in [("name", "Zone"), ("side", "Side"), ("buffer_m", "Buffer, m")]:
                if key in common_keys:
                    tooltip_fields.append(key)
                    tooltip_aliases.append(alias)
    except Exception:
        tooltip_fields = []
        tooltip_aliases = []

    kwargs: Dict[str, Any] = {
        "data": zones_geojson,
        "name": "Allowed parking zones",
        "style_function": style_function,
        "highlight_function": lambda feature: {"weight": 4, "fillOpacity": 0.35},
    }
    if tooltip_fields:
        kwargs["tooltip"] = folium.GeoJsonTooltip(fields=tooltip_fields, aliases=tooltip_aliases, localize=True)

    folium.GeoJson(**kwargs).add_to(m)
    debug_log(f"MAP_LAYER: parking zones were added to the map from {zones_path}")


def load_json_data() -> Dict:
    if not JSON_DB_PATH.exists():
        raise FileNotFoundError(f"JSON DB not found: {JSON_DB_PATH}. Run main_pipeline.py first.")
    return json.loads(JSON_DB_PATH.read_text(encoding="utf-8"))


def load_gps_trajectory() -> np.ndarray:
    gps_files = sorted([p for p in TELEMETRY_DIR.glob("*.csv") if p.name.lower().startswith("gps")])
    if not gps_files:
        raise FileNotFoundError(f"No gps*.csv files found in: {TELEMETRY_DIR}")

    frames = []
    for path in gps_files:
        df = pd.read_csv(path)
        for col in ["nord", "east", "yaw"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["nord", "east", "yaw"])
        mask = (df["nord"] >= LAT_MIN) & (df["nord"] <= LAT_MAX)
        if FILTER_GPS_BY_LONGITUDE:
            mask = mask & (df["east"] >= LON_MIN) & (df["east"] <= LON_MAX)
        df = df[mask]
        frames.append(df[["nord", "east", "yaw"]])

    if not frames:
        raise RuntimeError("GPS trajectory is empty after filtering")
    df_all = pd.concat(frames, ignore_index=True)
    if df_all.empty:
        raise RuntimeError("GPS trajectory is empty after geographic filtering")
    return df_all[["nord", "east", "yaw"]].values.astype(float)


def load_stationary_cars() -> pd.DataFrame:
    data = load_json_data()
    rows = data.get("final_detections", [])
    df_all = pd.DataFrame(rows)
    if df_all.empty:
        return pd.DataFrame(columns=["latitude", "longitude", "side", "class_id", "is_stationary", "object_id"])

    for col in ["latitude", "longitude", "class_id", "object_id"]:
        if col in df_all.columns:
            df_all[col] = pd.to_numeric(df_all[col], errors="coerce")
    df_all = df_all.dropna(subset=["latitude", "longitude", "side", "class_id", "object_id"])

    # Map uses only vehicles. Person/small-object detections can be present in video, but they do not form parking places.
    df_candidates = df_all[df_all["class_id"].isin([0, 1])].copy()
    if "is_parking_candidate" in df_candidates.columns:
        df_candidates = df_candidates[df_candidates["is_parking_candidate"] == True].copy()  # noqa: E712

    if df_candidates.empty:
        return pd.DataFrame(columns=["latitude", "longitude", "side", "class_id", "is_stationary", "object_id"])

    valid_object_ids = []
    for object_id, group in df_candidates.groupby("object_id"):
        span_m = geo_span_m(group)
        if len(group) >= MAP_MIN_OBJECT_OBSERVATIONS and span_m <= MAP_MAX_OBJECT_SPAN_M:
            valid_object_ids.append(object_id)

    if not valid_object_ids:
        return pd.DataFrame(columns=["latitude", "longitude", "side", "class_id", "is_stationary", "object_id"])

    df = df_candidates[df_candidates["object_id"].isin(valid_object_ids)].copy()
    df = df[df["is_stationary"] == True].copy()  # noqa: E712
    return df.dropna(subset=["latitude", "longitude", "side"])


def load_traffic_events() -> pd.DataFrame:
    data = load_json_data()
    events = data.get("traffic_events", [])
    df = pd.DataFrame(events)
    if df.empty:
        return pd.DataFrame(columns=["latitude", "longitude", "yaw", "side", "traffic_state"])
    for col in ["latitude", "longitude", "yaw", "vehicle_count", "road_count", "parking_count"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "side", "traffic_state"])
    df = df[df["traffic_state"] == "heavy"].copy()
    return df


# ======================================================================
#                         MAP DRAWING HELPERS
# ======================================================================


def build_unknown_mask(tram_path: np.ndarray, traffic_events: pd.DataFrame, side: str) -> np.ndarray:
    mask = np.zeros(len(tram_path), dtype=bool)
    if not DRAW_TRAFFIC_UNKNOWN_ZONES or traffic_events.empty:
        return mask

    side_events = traffic_events[traffic_events["side"] == side]
    for _, event in side_events.iterrows():
        idx = nearest_path_index(tram_path, float(event["latitude"]), float(event["longitude"]))
        idx_start = find_index_at_dist(tram_path, idx, UNKNOWN_HALF_LENGTH_METERS, direction=-1)
        idx_end = find_index_at_dist(tram_path, idx, UNKNOWN_HALF_LENGTH_METERS, direction=1)
        a, b = min(idx_start, idx_end), max(idx_start, idx_end)
        mask[a : b + 1] = True
    return mask


def add_indexed_line_segments(
    m: folium.Map,
    tram_path: np.ndarray,
    mask: np.ndarray,
    side: str,
    color: str,
    weight: int,
    opacity: float,
    tooltip: str,
) -> None:
    start = None
    for idx, active in enumerate(mask):
        if active and start is None:
            start = idx
        if (not active or idx == len(mask) - 1) and start is not None:
            end = idx if active and idx == len(mask) - 1 else idx - 1
            if end > start:
                path = [get_curb_pt(tram_path[p][0], tram_path[p][1], tram_path[p][2], side) for p in range(start, end + 1)]
                if len(path) >= 2:
                    folium.PolyLine(path, color=color, weight=weight, opacity=opacity, tooltip=tooltip).add_to(m)
            start = None


def add_free_line(
    m: folium.Map,
    tram_path: np.ndarray,
    idx_start: int,
    idx_end: int,
    side: str,
    unknown_mask: np.ndarray | None = None,
) -> None:
    if idx_end <= idx_start:
        return

    mask = np.zeros(len(tram_path), dtype=bool)
    idx_start = max(0, int(idx_start))
    idx_end = min(len(tram_path) - 1, int(idx_end))
    mask[idx_start : idx_end + 1] = True
    if unknown_mask is not None and len(unknown_mask) == len(mask):
        mask = mask & (~unknown_mask)

    add_indexed_line_segments(
        m,
        tram_path,
        mask,
        side,
        color="green",
        weight=10,
        opacity=0.6,
        tooltip=f"Free side: {side}",
    )


def add_unknown_line(m: folium.Map, tram_path: np.ndarray, unknown_mask: np.ndarray, side: str) -> None:
    add_indexed_line_segments(
        m,
        tram_path,
        unknown_mask,
        side,
        color="orange",
        weight=12,
        opacity=0.75,
        tooltip=f"Unknown/occluded by heavy traffic: {side}",
    )


# ======================================================================
#                         MAP BUILDING
# ======================================================================



def build_map() -> None:
    reset_debug_log()
    debug_log("=== build_map parking-zone filter debug ===")
    debug_log(f"USE_PARKING_ZONE_FILTER={USE_PARKING_ZONE_FILTER}")
    debug_log(f"DRAW_PARKING_ALLOWED_ZONES={DRAW_PARKING_ALLOWED_ZONES}")
    debug_log(f"PARKING_ZONE_REQUIRE_SIDE_MATCH={PARKING_ZONE_REQUIRE_SIDE_MATCH}")
    debug_log(f"DRAW_REJECTED_PARKING_CANDIDATES_DEBUG={DRAW_REJECTED_PARKING_CANDIDATES_DEBUG}")

    tram_path = load_gps_trajectory()
    df_cars = load_stationary_cars()
    traffic_events = load_traffic_events()
    zones_path, parking_zones, parking_zones_geojson = load_parking_zones()

    debug_log(f"TRAM_PATH: points={len(tram_path)}")
    debug_log(f"STATIONARY_CARS_AFTER_ORIGINAL_FILTERS: rows={len(df_cars)}")
    if not df_cars.empty:
        debug_log(
            "STATIONARY_CARS_BOUNDS: "
            f"lat=[{df_cars['latitude'].min():.8f}, {df_cars['latitude'].max():.8f}], "
            f"lon=[{df_cars['longitude'].min():.8f}, {df_cars['longitude'].max():.8f}], "
            f"objects={df_cars['object_id'].nunique() if 'object_id' in df_cars.columns else 'unknown'}"
        )
    debug_log(f"TRAFFIC_EVENTS_HEAVY: rows={len(traffic_events)}")

    center_lat = (LAT_MIN + LAT_MAX) / 2.0
    center_lon = (LON_MIN + LON_MAX) / 2.0
    # Use map center as a stable local reference for polygon point checks.
    ref_lat, ref_lon = center_lat, center_lon
    debug_log(f"POINT_IN_POLYGON_REFERENCE: ref_lat={ref_lat:.8f}, ref_lon={ref_lon:.8f}")

    m = folium.Map(location=[center_lat, center_lon], zoom_start=MAP_ZOOM_START, tiles=MAP_TILES)

    # Draw user-defined allowed parking zones before markers, so markers stay visible on top.
    add_parking_zones_to_map(m, parking_zones_geojson, zones_path)

    # Draw tram trajectory for orientation.
    folium.PolyLine(
        [(p[0], p[1]) for p in tram_path],
        color="gray",
        weight=3,
        opacity=0.35,
        tooltip="Tram GPS path",
    ).add_to(m)

    unknown_masks = {side: build_unknown_mask(tram_path, traffic_events, side) for side in ["left", "right"]}

    total_clusters = 0
    accepted_clusters = 0
    rejected_clusters = 0

    for side in ["left", "right"]:
        side_data = df_cars[df_cars["side"] == side]
        color = "blue" if side == "left" else "purple"
        unknown_mask = unknown_masks[side]
        debug_log(f"SIDE_START: side={side}, rows={len(side_data)}")

        if side_data.empty:
            debug_log(f"SIDE_EMPTY: side={side}. Drawing free/unknown lines only.")
            add_free_line(m, tram_path, 0, len(tram_path) - 1, side, unknown_mask=unknown_mask)
            add_unknown_line(m, tram_path, unknown_mask, side)
            continue

        coords = side_data[["latitude", "longitude"]].values.astype(float)
        clustering = DBSCAN(eps=CLUSTER_EPS_METERS / EARTH_RADIUS_M, min_samples=CLUSTER_MIN_SAMPLES).fit(np.radians(coords))

        unique_cars = []
        labels = clustering.labels_
        cluster_ids = [cluster_id for cluster_id in sorted(set(labels)) if cluster_id != -1]
        debug_log(f"SIDE_CLUSTERING: side={side}, clusters={len(cluster_ids)}, eps_m={CLUSTER_EPS_METERS}")

        for cluster_id in cluster_ids:
            cluster_rows = side_data.iloc[np.where(labels == cluster_id)[0]]
            center = cluster_rows[["latitude", "longitude"]].values.astype(float).mean(axis=0)
            idx = nearest_path_index(tram_path, center[0], center[1])
            t_lat, t_lon, t_yaw = tram_path[idx]
            curb_pos = get_curb_pt(t_lat, t_lon, t_yaw, side)
            obs_count = len(cluster_rows)
            obj_count = cluster_rows["object_id"].nunique() if "object_id" in cluster_rows.columns else 1
            avg_conf = float(pd.to_numeric(cluster_rows.get("confidence", pd.Series(dtype=float)), errors="coerce").mean())
            total_clusters += 1

            # IMPORTANT:
            # The old map drew the marker at curb_pos, not at the raw cluster center.
            # Therefore the GeoJSON filter checks curb_pos, because you drew zones over the old markers.
            allowed_marker, marker_reason, marker_zone, marker_nearest_m = point_in_parking_zones(
                lat=float(curb_pos[0]),
                lon=float(curb_pos[1]),
                side=side,
                zones=parking_zones,
                ref_lat=ref_lat,
                ref_lon=ref_lon,
            )
            # Raw center is logged only for diagnostics. It is not used for filtering.
            allowed_raw, raw_reason, raw_zone, raw_nearest_m = point_in_parking_zones(
                lat=float(center[0]),
                lon=float(center[1]),
                side=side,
                zones=parking_zones,
                ref_lat=ref_lat,
                ref_lon=ref_lon,
            )

            object_ids = sorted(set(int(x) for x in cluster_rows["object_id"].dropna().values)) if "object_id" in cluster_rows.columns else []
            action = "ACCEPT" if allowed_marker else "REJECT"
            debug_log(
                "CLUSTER_CHECK: "
                f"action={action}, side={side}, cluster_id={cluster_id}, obs={obs_count}, objects={object_ids}, "
                f"raw_center_lat={float(center[0]):.8f}, raw_center_lon={float(center[1]):.8f}, "
                f"marker_lat={float(curb_pos[0]):.8f}, marker_lon={float(curb_pos[1]):.8f}, tram_idx={idx}, "
                f"marker_allowed={allowed_marker}, marker_reason={marker_reason}, marker_zone={marker_zone}, marker_nearest_m={marker_nearest_m:.2f}, "
                f"raw_allowed={allowed_raw}, raw_reason={raw_reason}, raw_zone={raw_zone}, raw_nearest_m={raw_nearest_m:.2f}, "
                f"avg_conf={avg_conf:.3f}"
            )

            if not allowed_marker:
                rejected_clusters += 1
                if DRAW_REJECTED_PARKING_CANDIDATES_DEBUG:
                    folium.CircleMarker(
                        location=curb_pos,
                        radius=3,
                        color="red",
                        fill=True,
                        fill_color="red",
                        fill_opacity=0.75,
                        tooltip=(
                            f"REJECTED {side} cluster #{cluster_id} | "
                            f"reason={marker_reason} | nearest={marker_nearest_m:.1f}m"
                        ),
                    ).add_to(m)
                continue

            accepted_clusters += 1
            unique_cars.append({"idx": idx, "coords": curb_pos, "obs_count": obs_count, "obj_count": obj_count})
            tooltip = (
                f"{side} parked car cluster #{cluster_id} | "
                f"observations={obs_count}, objects={obj_count}, avg_conf={avg_conf:.2f} | "
                f"parking_zone={marker_zone or 'filter_skipped'}"
            )
            folium.CircleMarker(
                location=curb_pos,
                radius=4,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.85,
                tooltip=tooltip,
            ).add_to(m)

        unique_cars.sort(key=lambda x: x["idx"])
        debug_log(f"SIDE_RESULT: side={side}, accepted_clusters={len(unique_cars)}, rejected_clusters_so_far={rejected_clusters}")

        if not unique_cars:
            add_free_line(m, tram_path, 0, len(tram_path) - 1, side, unknown_mask=unknown_mask)
            add_unknown_line(m, tram_path, unknown_mask, side)
            continue

        # 1) Free gap before the first car.
        first_car_idx = unique_cars[0]["idx"]
        start_gap_idx = find_index_at_dist(tram_path, first_car_idx, HALF_CAR, direction=-1)
        if start_gap_idx > 20:
            add_free_line(m, tram_path, 0, start_gap_idx, side, unknown_mask=unknown_mask)

        # 2) Free gaps between cars.
        for i in range(len(unique_cars) - 1):
            c1 = unique_cars[i]
            c2 = unique_cars[i + 1]
            dist_m = haversine(c1["coords"][0], c1["coords"][1], c2["coords"][0], c2["coords"][1])
            if (dist_m - AVG_CAR_LEN) >= REQUIRED_GAP:
                idx_s = find_index_at_dist(tram_path, c1["idx"], HALF_CAR, direction=1)
                idx_e = find_index_at_dist(tram_path, c2["idx"], HALF_CAR, direction=-1)
                add_free_line(m, tram_path, idx_s, idx_e, side, unknown_mask=unknown_mask)

        # 3) Free gap after the last car.
        last_car_idx = unique_cars[-1]["idx"]
        end_gap_idx = find_index_at_dist(tram_path, last_car_idx, HALF_CAR, direction=1)
        if len(tram_path) - 1 > end_gap_idx + 20:
            add_free_line(m, tram_path, end_gap_idx, len(tram_path) - 1, side, unknown_mask=unknown_mask)

        add_unknown_line(m, tram_path, unknown_mask, side)

    folium.LayerControl(collapsed=False).add_to(m)

    OUTPUT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(OUTPUT_MAP_PATH))
    debug_log(
        "SUMMARY: "
        f"total_clusters={total_clusters}, accepted_clusters={accepted_clusters}, rejected_clusters={rejected_clusters}, "
        f"zones_loaded={len(parking_zones)}, zones_path={zones_path}"
    )
    print(f"Map saved: {OUTPUT_MAP_PATH}")
    if DEBUG_PARKING_ZONE_FILTER:
        print(f"Parking-zone debug log saved: {PARKING_ZONE_DEBUG_LOG_PATH}")
        print(
            "Parking-zone filter summary: "
            f"accepted {accepted_clusters} of {total_clusters} clusters; rejected {rejected_clusters}."
        )


if __name__ == "__main__":
    build_map()
