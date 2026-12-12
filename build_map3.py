"""
Builds final_parking_map_hybrid.html from two independent outputs:

1) Tracking-based detections:
   - data/json_db/hybrid_tracking_detections.json
   - fallback: data/json_db/parking_detections.json

2) Single-frame votes:
   - data/json_db/hybrid_single_frame_votes.json
   - fallback: data/json_db/single_frame_parking_votes.json

Final hybrid rule:
A parked-car marker is drawn only when a tracking-based cluster and a single-frame
cluster confirm approximately the same parking position on the same side.

Output:
- outputs/final_parking_map_hybrid.html
- outputs/hybrid_map_debug.log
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

TRACKING_JSON_PATH = ROOT_DIR / "data" / "json_db" / "hybrid_tracking_detections.json"
TRACKING_JSON_FALLBACK_PATHS = [ROOT_DIR / "data" / "json_db" / "parking_detections.json"]

SINGLE_FRAME_JSON_PATH = ROOT_DIR / "data" / "json_db" / "hybrid_single_frame_votes.json"
SINGLE_FRAME_JSON_FALLBACK_PATHS = [ROOT_DIR / "data" / "json_db" / "single_frame_parking_votes.json"]

TELEMETRY_DIR = ROOT_DIR / "data" / "telemetry"
OUTPUT_MAP_PATH = ROOT_DIR / "outputs" / "final_parking_map_hybrid.html"

PARKING_ZONES_PATH = ROOT_DIR / "data" / "map" / "parking_allowed_zones.geojson"
PARKING_ZONES_FALLBACK_PATHS = [
    ROOT_DIR / "parking_allowed_zones.geojson",
    ROOT_DIR / "outputs" / "parking_allowed_zones.geojson",
]
DRAW_PARKING_ALLOWED_ZONES = True
USE_PARKING_ZONE_FILTER = True
PARKING_ZONE_REQUIRE_SIDE_MATCH = False

# Geographic bounds from the original project / task.
LAT_MIN, LAT_MAX = 59.915973, 59.925523
LON_MIN, LON_MAX = 30.350783, 30.357227
FILTER_GPS_BY_LONGITUDE = False

AVG_CAR_LEN = 4.5
HALF_CAR = AVG_CAR_LEN / 2.0
REQUIRED_GAP = 6.0
SIDE_OFFSET_METERS = 4.8
EARTH_RADIUS_M = 6371000.0
METERS_PER_DEGREE = 111132.0

# Tracking method clustering.
TRACKING_CLUSTER_EPS_METERS = 3.5
TRACKING_CLUSTER_MIN_SAMPLES = 1
MAP_MIN_OBJECT_OBSERVATIONS = 2
MAP_MAX_OBJECT_SPAN_M = 28.0

# Single-frame method clustering.
SINGLE_FRAME_MIN_VOTES_PER_CLUSTER = 1
SINGLE_FRAME_CLUSTER_EPS_METERS = 2.2
SINGLE_FRAME_CLUSTER_MIN_SAMPLES = 1
SINGLE_FRAME_MAX_CLUSTER_SPAN_M = 15
SINGLE_FRAME_MIN_CONFIDENCE_FOR_MAP = 0.0

# Hybrid intersection.
# If the final map positions of tracking-cluster and single-frame-cluster are within this distance,
# they are treated as the same physical parked vehicle and the hybrid marker is drawn.
HYBRID_MATCH_RADIUS_M = 6

# Heavy traffic events are drawn as orange unknown/occluded curb segments.
DRAW_TRAFFIC_UNKNOWN_ZONES = True
UNKNOWN_HALF_LENGTH_METERS = 14.0

MAP_TILES = "cartodbpositron"
MAP_ZOOM_START = 18

# Debugging.
DEBUG_HYBRID_MAP = True
HYBRID_MAP_DEBUG_LOG_PATH = ROOT_DIR / "outputs" / "hybrid_map_debug.log"
DRAW_METHOD_ONLY_DEBUG = True  # show rejected tracking-only / single-frame-only clusters as small diagnostics
DRAW_RAW_SINGLE_FRAME_VOTES_DEBUG = False


# ======================================================================
#                         DEBUG HELPERS
# ======================================================================


def reset_debug_log() -> None:
    if not DEBUG_HYBRID_MAP:
        return
    HYBRID_MAP_DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    HYBRID_MAP_DEBUG_LOG_PATH.write_text("", encoding="utf-8")


def debug_log(message: str) -> None:
    if not DEBUG_HYBRID_MAP:
        return
    HYBRID_MAP_DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with HYBRID_MAP_DEBUG_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(str(message) + "\n")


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


def geo_span_m(df: pd.DataFrame, lat_col: str = "latitude", lon_col: str = "longitude") -> float:
    if len(df) < 2:
        return 0.0
    coords = df[[lat_col, lon_col]].values.astype(float)
    max_span = 0.0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            max_span = max(max_span, haversine(coords[i][0], coords[i][1], coords[j][0], coords[j][1]))
    return float(max_span)


def nearest_path_index(tram_path: np.ndarray, lat: float, lon: float) -> int:
    dists_sq = np.sum((tram_path[:, :2] - np.array([float(lat), float(lon)])) ** 2, axis=1)
    return int(np.argmin(dists_sq))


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
    inside = False
    n = len(ring_xy)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = ring_xy[i]
        xj, yj = ring_xy[j]
        intersects = ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi)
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


def ring_lonlat_to_xy(ring_lonlat: List[List[float]], ref_lat: float, ref_lon: float) -> List[Tuple[float, float]]:
    ring_xy: List[Tuple[float, float]] = []
    for coord in ring_lonlat:
        if len(coord) < 2:
            continue
        lon, lat = float(coord[0]), float(coord[1])
        ring_xy.append(geo_to_xy_m(lat, lon, ref_lat, ref_lon))
    if len(ring_xy) >= 2 and abs(ring_xy[0][0] - ring_xy[-1][0]) < 1e-9 and abs(ring_xy[0][1] - ring_xy[-1][1]) < 1e-9:
        ring_xy = ring_xy[:-1]
    return ring_xy


# ======================================================================
#                         PARKING ZONES
# ======================================================================


def resolve_existing_path(primary: Path, fallbacks: List[Path]) -> Optional[Path]:
    for path in [primary] + list(fallbacks):
        if Path(path).exists():
            return Path(path)
    return None


def extract_parking_zone_polygons(feature: Dict[str, Any]) -> List[List[List[List[float]]]]:
    geometry = feature.get("geometry", {}) or {}
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if geom_type == "Polygon":
        return [coords]
    if geom_type == "MultiPolygon":
        return list(coords)
    return []


def load_parking_zones() -> Tuple[Optional[Path], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    path = resolve_existing_path(PARKING_ZONES_PATH, PARKING_ZONES_FALLBACK_PATHS)
    if path is None:
        debug_log("PARKING_ZONES: file not found; filtering disabled")
        return None, [], None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        debug_log(f"PARKING_ZONES: failed to read {path}: {exc}; filtering disabled")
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
            continue
        zones.append({
            "index": i,
            "name": str(props.get("name", f"parking_zone_{i + 1:02d}")),
            "side": str(props.get("side", "any")).lower(),
            "buffer_m": float(props.get("buffer_m", 0.0) or 0.0),
            "polygons": polygons,
        })
    debug_log(f"PARKING_ZONES: loaded {len(zones)} usable zone(s) from {path}")
    return path, zones, data


def parking_zone_reference(zones: List[Dict[str, Any]], tram_path: np.ndarray) -> Tuple[float, float]:
    lats: List[float] = []
    lons: List[float] = []
    for zone in zones:
        for polygon in zone.get("polygons", []):
            for ring in polygon[:1]:
                for coord in ring:
                    if len(coord) >= 2:
                        lons.append(float(coord[0]))
                        lats.append(float(coord[1]))
    if lats and lons:
        return float(np.mean(lats)), float(np.mean(lons))
    return float(np.mean(tram_path[:, 0])), float(np.mean(tram_path[:, 1]))


def point_in_parking_zones(
    lat: float,
    lon: float,
    side: str,
    zones: List[Dict[str, Any]],
    ref_lat: float,
    ref_lon: float,
) -> Tuple[bool, str, Optional[str], float]:
    if not USE_PARKING_ZONE_FILTER:
        return True, "parking_zone_filter_disabled", None, 0.0
    if not zones:
        return True, "no_parking_zones_loaded_filter_skipped", None, 0.0

    px, py = geo_to_xy_m(lat, lon, ref_lat, ref_lon)
    nearest_dist = float("inf")
    nearest_zone_name: Optional[str] = None

    for zone in zones:
        zone_side = str(zone.get("side", "any")).lower()
        if PARKING_ZONE_REQUIRE_SIDE_MATCH and zone_side not in ("any", str(side).lower()):
            continue

        buffer_m = float(zone.get("buffer_m", 0.0) or 0.0)
        zone_name = str(zone.get("name", "parking_zone"))
        for polygon in zone.get("polygons", []):
            if not polygon:
                continue
            outer_ring = ring_lonlat_to_xy(polygon[0], ref_lat, ref_lon)
            if len(outer_ring) < 3:
                continue
            inside_outer = point_in_ring_xy(px, py, outer_ring)
            dist_outer = min_distance_to_ring_m(px, py, outer_ring)
            if dist_outer < nearest_dist:
                nearest_dist = dist_outer
                nearest_zone_name = zone_name

            inside_hole = False
            for hole_ring_lonlat in polygon[1:]:
                hole_ring = ring_lonlat_to_xy(hole_ring_lonlat, ref_lat, ref_lon)
                if len(hole_ring) >= 3 and point_in_ring_xy(px, py, hole_ring):
                    inside_hole = True
                    break

            if inside_outer and not inside_hole:
                return True, "inside_zone", zone_name, 0.0
            if not inside_hole and buffer_m > 0 and dist_outer <= buffer_m:
                return True, f"near_zone_buffer_{buffer_m:.1f}m", zone_name, float(dist_outer)

    return False, "outside_allowed_parking_zones", nearest_zone_name, float(nearest_dist)


def add_parking_zones_to_map(m: folium.Map, zones_geojson: Optional[Dict[str, Any]], zones_path: Optional[Path]) -> None:
    if not DRAW_PARKING_ALLOWED_ZONES or zones_geojson is None:
        return

    def style_function(feature: Dict[str, Any]) -> Dict[str, Any]:
        side = str((feature.get("properties", {}) or {}).get("side", "any")).lower()
        if side == "left":
            color, fill = "#00aa00", "#66ff66"
        elif side == "right":
            color, fill = "#0066cc", "#66b3ff"
        else:
            color, fill = "#008800", "#66ff66"
        return {"color": color, "weight": 2, "fillColor": fill, "fillOpacity": 0.22}

    kwargs: Dict[str, Any] = {
        "data": zones_geojson,
        "name": "Allowed parking zones",
        "style_function": style_function,
        "highlight_function": lambda feature: {"weight": 4, "fillOpacity": 0.35},
    }

    try:
        features = zones_geojson.get("features", []) if isinstance(zones_geojson, dict) else []
        if features:
            common_keys = set((features[0].get("properties", {}) or {}).keys())
            for feature in features[1:]:
                common_keys &= set((feature.get("properties", {}) or {}).keys())
            fields = [k for k in ["name", "side", "buffer_m"] if k in common_keys]
            aliases = {"name": "Zone", "side": "Side", "buffer_m": "Buffer, m"}
            if fields:
                kwargs["tooltip"] = folium.GeoJsonTooltip(fields=fields, aliases=[aliases.get(k, k) for k in fields], localize=True)
    except Exception:
        pass

    folium.GeoJson(**kwargs).add_to(m)
    debug_log(f"MAP_LAYER: parking zones added from {zones_path}")


# ======================================================================
#                         LOADERS
# ======================================================================


def load_json_from_candidates(primary: Path, fallbacks: List[Path], label: str) -> Tuple[Path, Dict[str, Any]]:
    path = resolve_existing_path(primary, fallbacks)
    if path is None:
        raise FileNotFoundError(f"{label} JSON not found. Tried: {[str(primary)] + [str(p) for p in fallbacks]}")
    data = json.loads(path.read_text(encoding="utf-8"))
    debug_log(f"LOAD_JSON: {label} loaded from {path}")
    return path, data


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


def load_tracking_rows() -> pd.DataFrame:
    _, data = load_json_from_candidates(TRACKING_JSON_PATH, TRACKING_JSON_FALLBACK_PATHS, "tracking")
    rows = data.get("final_detections", [])
    df_all = pd.DataFrame(rows)
    if df_all.empty:
        return pd.DataFrame(columns=["latitude", "longitude", "side", "class_id", "is_stationary", "object_id"])

    for col in ["latitude", "longitude", "class_id", "object_id", "confidence"]:
        if col in df_all.columns:
            df_all[col] = pd.to_numeric(df_all[col], errors="coerce")
    df_all = df_all.dropna(subset=["latitude", "longitude", "side", "class_id", "object_id"])
    df_candidates = df_all[df_all["class_id"].isin([0, 1])].copy()
    if "is_parking_candidate" in df_candidates.columns:
        df_candidates = df_candidates[df_candidates["is_parking_candidate"] == True].copy()  # noqa: E712

    if df_candidates.empty:
        return pd.DataFrame(columns=["latitude", "longitude", "side", "class_id", "is_stationary", "object_id"])

    valid_object_ids = []
    for object_id, group in df_candidates.groupby("object_id"):
        span_m = geo_span_m(group, "latitude", "longitude")
        if len(group) >= MAP_MIN_OBJECT_OBSERVATIONS and span_m <= MAP_MAX_OBJECT_SPAN_M:
            valid_object_ids.append(object_id)

    if not valid_object_ids:
        return pd.DataFrame(columns=["latitude", "longitude", "side", "class_id", "is_stationary", "object_id"])

    df = df_candidates[df_candidates["object_id"].isin(valid_object_ids)].copy()
    if "is_stationary" in df.columns:
        df = df[df["is_stationary"] == True].copy()  # noqa: E712
    if "is_map_duplicate" in df.columns:
        df = df[df["is_map_duplicate"] != True].copy()  # noqa: E712
    return df.dropna(subset=["latitude", "longitude", "side"])


def load_single_frame_votes() -> pd.DataFrame:
    _, data = load_json_from_candidates(SINGLE_FRAME_JSON_PATH, SINGLE_FRAME_JSON_FALLBACK_PATHS, "single_frame")
    rows = data.get("single_frame_votes", [])
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["map_latitude", "map_longitude", "side", "class_id", "confidence", "frame_id", "zone_allowed"])

    for col in [
        "latitude", "longitude", "marker_latitude", "marker_longitude", "zone_check_latitude", "zone_check_longitude",
        "class_id", "frame_id", "confidence", "cam_x", "cam_z",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["latitude", "longitude", "side", "class_id", "frame_id", "confidence"])
    df = df[df["class_id"].isin([0, 1])].copy()
    if "zone_allowed" in df.columns:
        df = df[df["zone_allowed"] == True].copy()  # noqa: E712
    if SINGLE_FRAME_MIN_CONFIDENCE_FOR_MAP > 0:
        df = df[df["confidence"] >= SINGLE_FRAME_MIN_CONFIDENCE_FOR_MAP].copy()

    # build_map2 and main_pipeline2 store the marker coordinate that matches the map display.
    if "marker_latitude" in df.columns and "marker_longitude" in df.columns:
        df["map_latitude"] = df["marker_latitude"]
        df["map_longitude"] = df["marker_longitude"]
    elif "zone_check_latitude" in df.columns and "zone_check_longitude" in df.columns:
        df["map_latitude"] = df["zone_check_latitude"]
        df["map_longitude"] = df["zone_check_longitude"]
    else:
        df["map_latitude"] = df["latitude"]
        df["map_longitude"] = df["longitude"]

    df = df.dropna(subset=["map_latitude", "map_longitude"])
    return df


def load_traffic_events() -> pd.DataFrame:
    # Prefer tracking JSON because it is always written in the hybrid pipeline.
    for primary, fallbacks, label in [
        (TRACKING_JSON_PATH, TRACKING_JSON_FALLBACK_PATHS, "tracking"),
        (SINGLE_FRAME_JSON_PATH, SINGLE_FRAME_JSON_FALLBACK_PATHS, "single_frame"),
    ]:
        try:
            _, data = load_json_from_candidates(primary, fallbacks, label)
        except Exception:
            continue
        events = data.get("traffic_events", [])
        df = pd.DataFrame(events)
        if df.empty:
            continue
        for col in ["latitude", "longitude", "yaw", "vehicle_count", "road_count", "parking_count"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["latitude", "longitude", "side", "traffic_state"])
        df = df[df["traffic_state"] == "heavy"].copy()
        return df
    return pd.DataFrame(columns=["latitude", "longitude", "yaw", "side", "traffic_state"])


# ======================================================================
#                         CLUSTER BUILDERS
# ======================================================================


def cluster_tracking_method(
    tram_path: np.ndarray,
    df_tracking: pd.DataFrame,
    zones: List[Dict[str, Any]],
    ref_lat: float,
    ref_lon: float,
) -> List[Dict[str, Any]]:
    clusters: List[Dict[str, Any]] = []
    if df_tracking.empty:
        debug_log("TRACKING: no rows after loading/filtering")
        return clusters

    for side in ["left", "right"]:
        side_data = df_tracking[df_tracking["side"] == side].copy()
        debug_log(f"TRACKING: side={side}, rows_before_clustering={len(side_data)}")
        if side_data.empty:
            continue
        coords = side_data[["latitude", "longitude"]].values.astype(float)
        labels = DBSCAN(
            eps=TRACKING_CLUSTER_EPS_METERS / EARTH_RADIUS_M,
            min_samples=TRACKING_CLUSTER_MIN_SAMPLES,
        ).fit(np.radians(coords)).labels_

        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            rows = side_data.iloc[np.where(labels == cluster_id)[0]].copy()
            raw_center = rows[["latitude", "longitude"]].values.astype(float).mean(axis=0)
            idx = nearest_path_index(tram_path, raw_center[0], raw_center[1])
            t_lat, t_lon, t_yaw = tram_path[idx]
            marker_lat, marker_lon = get_curb_pt(t_lat, t_lon, t_yaw, side)
            allowed, reason, zone_name, nearest_dist = point_in_parking_zones(marker_lat, marker_lon, side, zones, ref_lat, ref_lon)
            if not allowed:
                debug_log(
                    f"TRACKING_REJECT_ZONE: side={side}, cluster={cluster_id}, marker=({marker_lat:.8f},{marker_lon:.8f}), "
                    f"reason={reason}, nearest_zone={zone_name}, nearest_dist_m={nearest_dist:.2f}"
                )
                continue
            avg_conf = float(pd.to_numeric(rows.get("confidence", pd.Series(dtype=float)), errors="coerce").mean())
            span_m = geo_span_m(rows, "latitude", "longitude")
            obj_count = rows["object_id"].nunique() if "object_id" in rows.columns else 1
            clusters.append({
                "method": "tracking",
                "side": side,
                "cluster_id": int(cluster_id),
                "idx": int(idx),
                "lat": float(marker_lat),
                "lon": float(marker_lon),
                "raw_lat": float(raw_center[0]),
                "raw_lon": float(raw_center[1]),
                "obs_count": int(len(rows)),
                "obj_count": int(obj_count),
                "avg_conf": avg_conf if not math.isnan(avg_conf) else 0.0,
                "span_m": float(span_m),
                "zone_name": zone_name or "",
            })
            debug_log(
                f"TRACKING_ACCEPT: side={side}, cluster={cluster_id}, obs={len(rows)}, objects={obj_count}, "
                f"span_m={span_m:.2f}, marker=({marker_lat:.8f},{marker_lon:.8f}), zone={zone_name}"
            )
    return clusters


def cluster_single_frame_method(
    tram_path: np.ndarray,
    df_single: pd.DataFrame,
    zones: List[Dict[str, Any]],
    ref_lat: float,
    ref_lon: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    accepted_clusters: List[Dict[str, Any]] = []
    rejected_clusters: List[Dict[str, Any]] = []
    if df_single.empty:
        debug_log("SINGLE_FRAME: no accepted zone votes after loading/filtering")
        return accepted_clusters, rejected_clusters

    for side in ["left", "right"]:
        side_data = df_single[df_single["side"] == side].copy()
        debug_log(f"SINGLE_FRAME: side={side}, votes_before_clustering={len(side_data)}")
        if side_data.empty:
            continue
        coords = side_data[["map_latitude", "map_longitude"]].values.astype(float)
        labels = DBSCAN(
            eps=SINGLE_FRAME_CLUSTER_EPS_METERS / EARTH_RADIUS_M,
            min_samples=SINGLE_FRAME_CLUSTER_MIN_SAMPLES,
        ).fit(np.radians(coords)).labels_

        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            rows = side_data.iloc[np.where(labels == cluster_id)[0]].copy()
            center = rows[["map_latitude", "map_longitude"]].values.astype(float).mean(axis=0)
            idx = nearest_path_index(tram_path, center[0], center[1])
            span_m = geo_span_m(rows, "map_latitude", "map_longitude")
            vote_count = len(rows)
            frame_count = rows["frame_id"].nunique() if "frame_id" in rows.columns else vote_count
            avg_conf = float(pd.to_numeric(rows.get("confidence", pd.Series(dtype=float)), errors="coerce").mean())
            allowed, reason, zone_name, nearest_dist = point_in_parking_zones(center[0], center[1], side, zones, ref_lat, ref_lon)

            base_cluster = {
                "method": "single_frame",
                "side": side,
                "cluster_id": int(cluster_id),
                "idx": int(idx),
                "lat": float(center[0]),
                "lon": float(center[1]),
                "vote_count": int(vote_count),
                "frame_count": int(frame_count),
                "avg_conf": avg_conf if not math.isnan(avg_conf) else 0.0,
                "span_m": float(span_m),
                "zone_name": zone_name or "",
                "reject_reason": "",
            }

            reject_reason = ""
            if vote_count < SINGLE_FRAME_MIN_VOTES_PER_CLUSTER:
                reject_reason = f"votes<{SINGLE_FRAME_MIN_VOTES_PER_CLUSTER}"
            elif span_m > SINGLE_FRAME_MAX_CLUSTER_SPAN_M:
                reject_reason = f"span>{SINGLE_FRAME_MAX_CLUSTER_SPAN_M:.1f}m"
            elif not allowed:
                reject_reason = f"zone:{reason}, nearest={nearest_dist:.2f}m"

            if reject_reason:
                base_cluster["reject_reason"] = reject_reason
                rejected_clusters.append(base_cluster)
                debug_log(
                    f"SINGLE_FRAME_REJECT: side={side}, cluster={cluster_id}, votes={vote_count}, "
                    f"frames={frame_count}, span_m={span_m:.2f}, reason={reject_reason}, center=({center[0]:.8f},{center[1]:.8f})"
                )
                continue

            accepted_clusters.append(base_cluster)
            debug_log(
                f"SINGLE_FRAME_ACCEPT: side={side}, cluster={cluster_id}, votes={vote_count}, "
                f"frames={frame_count}, span_m={span_m:.2f}, center=({center[0]:.8f},{center[1]:.8f}), zone={zone_name}"
            )
    return accepted_clusters, rejected_clusters


def intersect_clusters(tracking_clusters: List[Dict[str, Any]], single_clusters: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    hybrid: List[Dict[str, Any]] = []
    tracking_only: List[Dict[str, Any]] = []
    used_single: set[int] = set()

    for tr_idx, tr in enumerate(tracking_clusters):
        best_idx: Optional[int] = None
        best_dist = float("inf")
        for sf_idx, sf in enumerate(single_clusters):
            if sf_idx in used_single:
                continue
            if str(sf.get("side")) != str(tr.get("side")):
                continue
            dist = haversine(tr["lat"], tr["lon"], sf["lat"], sf["lon"])
            if dist < best_dist:
                best_dist = float(dist)
                best_idx = sf_idx

        if best_idx is None or best_dist > HYBRID_MATCH_RADIUS_M:
            tracking_only.append(tr)
            debug_log(
                f"HYBRID_REJECT_TRACKING_ONLY: side={tr['side']}, tracking_cluster={tr['cluster_id']}, "
                f"nearest_sf_dist_m={best_dist if best_dist < float('inf') else -1:.2f}"
            )
            continue

        sf = single_clusters[best_idx]
        used_single.add(best_idx)
        lat = (float(tr["lat"]) + float(sf["lat"])) / 2.0
        lon = (float(tr["lon"]) + float(sf["lon"])) / 2.0
        idx = int(round((int(tr["idx"]) + int(sf["idx"])) / 2.0))
        hybrid_cluster = {
            "side": tr["side"],
            "lat": float(lat),
            "lon": float(lon),
            "idx": int(idx),
            "tracking_cluster_id": tr["cluster_id"],
            "single_frame_cluster_id": sf["cluster_id"],
            "match_dist_m": float(best_dist),
            "tracking_obs_count": int(tr.get("obs_count", 0)),
            "tracking_obj_count": int(tr.get("obj_count", 0)),
            "single_frame_vote_count": int(sf.get("vote_count", 0)),
            "single_frame_frame_count": int(sf.get("frame_count", 0)),
            "avg_conf_tracking": float(tr.get("avg_conf", 0.0)),
            "avg_conf_single_frame": float(sf.get("avg_conf", 0.0)),
            "zone_name": tr.get("zone_name") or sf.get("zone_name") or "",
        }
        hybrid.append(hybrid_cluster)
        debug_log(
            f"HYBRID_ACCEPT: side={tr['side']}, tracking_cluster={tr['cluster_id']}, "
            f"single_frame_cluster={sf['cluster_id']}, dist_m={best_dist:.2f}, "
            f"tracking_obs={tr.get('obs_count', 0)}, sf_votes={sf.get('vote_count', 0)}"
        )

    single_only = [sf for idx, sf in enumerate(single_clusters) if idx not in used_single]
    for sf in single_only:
        debug_log(f"HYBRID_REJECT_SINGLE_FRAME_ONLY: side={sf['side']}, single_frame_cluster={sf['cluster_id']}")

    return hybrid, tracking_only, single_only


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


def add_free_line(m: folium.Map, tram_path: np.ndarray, idx_start: int, idx_end: int, side: str, unknown_mask: np.ndarray | None = None) -> None:
    if idx_end <= idx_start:
        return
    mask = np.zeros(len(tram_path), dtype=bool)
    idx_start = max(0, int(idx_start))
    idx_end = min(len(tram_path) - 1, int(idx_end))
    mask[idx_start : idx_end + 1] = True
    if unknown_mask is not None and len(unknown_mask) == len(mask):
        mask = mask & (~unknown_mask)
    add_indexed_line_segments(m, tram_path, mask, side, color="green", weight=10, opacity=0.6, tooltip=f"Hybrid free side: {side}")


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


def add_cluster_marker(m: folium.Map, cluster: Dict[str, Any], color: str, radius: int, tooltip: str, fill_opacity: float = 0.9) -> None:
    folium.CircleMarker(
        location=(float(cluster["lat"]), float(cluster["lon"])),
        radius=radius,
        color=color,
        fill=True,
        fill_color=color,
        fill_opacity=fill_opacity,
        tooltip=tooltip,
    ).add_to(m)


# ======================================================================
#                         MAP BUILDING
# ======================================================================


def build_map() -> None:
    reset_debug_log()
    tram_path = load_gps_trajectory()
    zones_path, zones, zones_geojson = load_parking_zones()
    ref_lat, ref_lon = parking_zone_reference(zones, tram_path)
    debug_log(f"REFERENCE: lat={ref_lat:.8f}, lon={ref_lon:.8f}")

    df_tracking = load_tracking_rows()
    df_single = load_single_frame_votes()
    traffic_events = load_traffic_events()

    tracking_clusters = cluster_tracking_method(tram_path, df_tracking, zones, ref_lat, ref_lon)
    single_clusters, rejected_single_clusters = cluster_single_frame_method(tram_path, df_single, zones, ref_lat, ref_lon)
    hybrid_clusters, tracking_only_clusters, single_only_clusters = intersect_clusters(tracking_clusters, single_clusters)

    center_lat = (LAT_MIN + LAT_MAX) / 2.0
    center_lon = (LON_MIN + LON_MAX) / 2.0
    m = folium.Map(location=[center_lat, center_lon], zoom_start=MAP_ZOOM_START, tiles=MAP_TILES)

    folium.PolyLine(
        [(p[0], p[1]) for p in tram_path],
        color="gray",
        weight=3,
        opacity=0.35,
        tooltip="Tram GPS path",
    ).add_to(m)

    add_parking_zones_to_map(m, zones_geojson, zones_path)

    if DRAW_RAW_SINGLE_FRAME_VOTES_DEBUG and not df_single.empty:
        for _, row in df_single.iterrows():
            folium.CircleMarker(
                location=(float(row["map_latitude"]), float(row["map_longitude"])),
                radius=1.5,
                color="#999999",
                fill=True,
                fill_color="#999999",
                fill_opacity=0.35,
                tooltip=f"raw single-frame vote | frame={row.get('frame_id', '?')} | side={row.get('side', '?')}",
            ).add_to(m)

    # Draw final hybrid markers first/last? Put diagnostics first, final hybrid last.
    if DRAW_METHOD_ONLY_DEBUG:
        for cluster in tracking_only_clusters:
            tooltip = (
                f"Tracking-only rejected by hybrid | side={cluster['side']} | "
                f"tracking_obs={cluster.get('obs_count', 0)} | objects={cluster.get('obj_count', 0)}"
            )
            add_cluster_marker(m, cluster, color="red", radius=3, tooltip=tooltip, fill_opacity=0.55)
        for cluster in single_only_clusters:
            tooltip = (
                f"Single-frame-only rejected by hybrid | side={cluster['side']} | "
                f"votes={cluster.get('vote_count', 0)} | frames={cluster.get('frame_count', 0)}"
            )
            add_cluster_marker(m, cluster, color="darkorange", radius=3, tooltip=tooltip, fill_opacity=0.55)
        for cluster in rejected_single_clusters:
            tooltip = (
                f"Rejected single-frame cluster | side={cluster['side']} | "
                f"votes={cluster.get('vote_count', 0)} | reason={cluster.get('reject_reason', '')}"
            )
            add_cluster_marker(m, cluster, color="black", radius=2, tooltip=tooltip, fill_opacity=0.45)

    for i, cluster in enumerate(hybrid_clusters, start=1):
        color = "darkgreen" if cluster["side"] == "left" else "cadetblue"
        tooltip = (
            f"HYBRID parked car #{i} | side={cluster['side']} | "
            f"tracking_cluster={cluster['tracking_cluster_id']} | sf_cluster={cluster['single_frame_cluster_id']} | "
            f"match_dist={cluster['match_dist_m']:.1f}m | "
            f"tracking_obs={cluster['tracking_obs_count']}, objects={cluster['tracking_obj_count']} | "
            f"sf_votes={cluster['single_frame_vote_count']}, sf_frames={cluster['single_frame_frame_count']} | "
            f"conf_tracking={cluster['avg_conf_tracking']:.2f}, conf_sf={cluster['avg_conf_single_frame']:.2f} | "
            f"zone={cluster.get('zone_name', '')}"
        )
        add_cluster_marker(m, cluster, color=color, radius=6, tooltip=tooltip, fill_opacity=0.95)

    unknown_masks = {side: build_unknown_mask(tram_path, traffic_events, side) for side in ["left", "right"]}

    for side in ["left", "right"]:
        side_hybrid = sorted([c for c in hybrid_clusters if c["side"] == side], key=lambda c: int(c["idx"]))
        unknown_mask = unknown_masks[side]

        if not side_hybrid:
            add_free_line(m, tram_path, 0, len(tram_path) - 1, side, unknown_mask=unknown_mask)
            add_unknown_line(m, tram_path, unknown_mask, side)
            continue

        first_car_idx = int(side_hybrid[0]["idx"])
        start_gap_idx = find_index_at_dist(tram_path, first_car_idx, HALF_CAR, direction=-1)
        if start_gap_idx > 20:
            add_free_line(m, tram_path, 0, start_gap_idx, side, unknown_mask=unknown_mask)

        for i in range(len(side_hybrid) - 1):
            c1 = side_hybrid[i]
            c2 = side_hybrid[i + 1]
            dist_m = haversine(c1["lat"], c1["lon"], c2["lat"], c2["lon"])
            if (dist_m - AVG_CAR_LEN) >= REQUIRED_GAP:
                idx_s = find_index_at_dist(tram_path, int(c1["idx"]), HALF_CAR, direction=1)
                idx_e = find_index_at_dist(tram_path, int(c2["idx"]), HALF_CAR, direction=-1)
                add_free_line(m, tram_path, idx_s, idx_e, side, unknown_mask=unknown_mask)

        last_car_idx = int(side_hybrid[-1]["idx"])
        end_gap_idx = find_index_at_dist(tram_path, last_car_idx, HALF_CAR, direction=1)
        if len(tram_path) - 1 > end_gap_idx + 20:
            add_free_line(m, tram_path, end_gap_idx, len(tram_path) - 1, side, unknown_mask=unknown_mask)

        add_unknown_line(m, tram_path, unknown_mask, side)

    folium.LayerControl(collapsed=False).add_to(m)

    OUTPUT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(OUTPUT_MAP_PATH))

    summary = {
        "tracking_clusters": len(tracking_clusters),
        "single_frame_clusters": len(single_clusters),
        "hybrid_clusters": len(hybrid_clusters),
        "tracking_only_rejected": len(tracking_only_clusters),
        "single_frame_only_rejected": len(single_only_clusters),
        "single_frame_rejected_by_internal_filters": len(rejected_single_clusters),
    }
    debug_log(f"SUMMARY: {json.dumps(summary, ensure_ascii=False)}")
    print(f"Hybrid map saved: {OUTPUT_MAP_PATH}")
    print(json.dumps(summary, ensure_ascii=False, indent=4))
    if DEBUG_HYBRID_MAP:
        print(f"Hybrid map debug log saved: {HYBRID_MAP_DEBUG_LOG_PATH}")


if __name__ == "__main__":
    build_map()
