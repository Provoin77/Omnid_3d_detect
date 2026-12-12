"""
Builds final_parking_map_single_frame.html from single-frame parking votes.

Input:
- data/json_db/single_frame_parking_votes.json
- data/telemetry/gps*.csv
- data/map/parking_allowed_zones.geojson

Output:
- outputs/final_parking_map_single_frame.html

This is variant 1 for the article/project:
- no object tracking is used for the final occupancy decision;
- every frame gives an independent occupied vote;
- close votes are aggregated into clusters on the map;
- user-drawn GeoJSON parking zones are displayed and used as a filter.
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
SINGLE_FRAME_JSON_PATH = ROOT_DIR / "data" / "json_db" / "single_frame_parking_votes.json"
TELEMETRY_DIR = ROOT_DIR / "data" / "telemetry"
OUTPUT_MAP_PATH = ROOT_DIR / "outputs" / "final_parking_map_single_frame.html"

# User-drawn parking polygons.
PARKING_ZONES_PATH = ROOT_DIR / "data" / "map" / "parking_allowed_zones.geojson"
PARKING_ZONES_FALLBACK_PATHS = [
    ROOT_DIR / "parking_allowed_zones.geojson",
    ROOT_DIR / "outputs" / "parking_allowed_zones.geojson",
]
DRAW_PARKING_ALLOWED_ZONES = True

# Geographic bounds from the original project / task.
LAT_MIN, LAT_MAX = 59.915973, 59.925523
LON_MIN, LON_MAX = 30.350783, 30.357227

AVG_CAR_LEN = 4.5
HALF_CAR = AVG_CAR_LEN / 2.0
REQUIRED_GAP = 6.0
SIDE_OFFSET_METERS = 4.8
EARTH_RADIUS_M = 6371000.0
METERS_PER_DEGREE = 111132.0

# Single-frame aggregation settings.
# MIN_VOTES = 1 is the pure single-frame variant: one valid frame can create an occupied cluster.
SINGLE_FRAME_MIN_VOTES_PER_CLUSTER = 1
SINGLE_FRAME_CLUSTER_EPS_METERS = 2.5
SINGLE_FRAME_CLUSTER_MIN_SAMPLES = 1
SINGLE_FRAME_MAX_CLUSTER_SPAN_M = 15.0

# Optional confidence threshold for final map. Keep 0.0 because the detector threshold is already
# applied in main_pipeline2.py. Increase to 0.30/0.40 only if there are too many weak votes.
SINGLE_FRAME_MIN_CONFIDENCE_FOR_MAP = 0.0

# Heavy traffic events are drawn as orange unknown/occluded curb segments.
DRAW_TRAFFIC_UNKNOWN_ZONES = True
UNKNOWN_HALF_LENGTH_METERS = 14.0

MAP_TILES = "cartodbpositron"
MAP_ZOOM_START = 18
FILTER_GPS_BY_LONGITUDE = False

# Debugging.
DEBUG_SINGLE_FRAME_MAP = True
SINGLE_FRAME_MAP_DEBUG_LOG_PATH = ROOT_DIR / "outputs" / "single_frame_map_debug.log"
DRAW_REJECTED_SINGLE_FRAME_CLUSTERS_DEBUG = True
DRAW_RAW_ACCEPTED_VOTES_DEBUG = True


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


def geo_span_m(df: pd.DataFrame, lat_col: str = "map_latitude", lon_col: str = "map_longitude") -> float:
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


def debug_log(message: str) -> None:
    if not DEBUG_SINGLE_FRAME_MAP:
        return
    SINGLE_FRAME_MAP_DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SINGLE_FRAME_MAP_DEBUG_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(str(message) + "\n")


def reset_debug_log() -> None:
    if DEBUG_SINGLE_FRAME_MAP:
        SINGLE_FRAME_MAP_DEBUG_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        SINGLE_FRAME_MAP_DEBUG_LOG_PATH.write_text("", encoding="utf-8")


# ======================================================================
#                         PARKING ZONES
# ======================================================================


def resolve_parking_zones_path() -> Optional[Path]:
    for path in [PARKING_ZONES_PATH] + list(PARKING_ZONES_FALLBACK_PATHS):
        if Path(path).exists():
            return Path(path)
    return None


def load_parking_zones_geojson() -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    path = resolve_parking_zones_path()
    if path is None:
        debug_log("PARKING_ZONES: not found")
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        debug_log(f"PARKING_ZONES: failed to read {path}: {exc}")
        return path, None

    features = data.get("features", []) if isinstance(data, dict) else []
    debug_log(f"PARKING_ZONES: loaded {len(features)} feature(s) from {path}")
    return path, data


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
                kwargs["tooltip"] = folium.GeoJsonTooltip(
                    fields=fields,
                    aliases=[aliases.get(k, k) for k in fields],
                    localize=True,
                )
    except Exception:
        pass

    folium.GeoJson(**kwargs).add_to(m)
    debug_log(f"MAP_LAYER: parking zones added from {zones_path}")


# ======================================================================
#                         LOADERS
# ======================================================================


def load_json_data() -> Dict[str, Any]:
    if not SINGLE_FRAME_JSON_PATH.exists():
        raise FileNotFoundError(f"Single-frame JSON not found: {SINGLE_FRAME_JSON_PATH}. Run main_pipeline2.py first.")
    return json.loads(SINGLE_FRAME_JSON_PATH.read_text(encoding="utf-8"))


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


def load_single_frame_votes() -> pd.DataFrame:
    data = load_json_data()
    rows = data.get("single_frame_votes", [])
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(
            columns=["map_latitude", "map_longitude", "side", "class_id", "confidence", "frame_id", "zone_allowed"]
        )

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
        df = df[df["confidence"] >= float(SINGLE_FRAME_MIN_CONFIDENCE_FOR_MAP)].copy()

    if df.empty:
        return pd.DataFrame(
            columns=["map_latitude", "map_longitude", "side", "class_id", "confidence", "frame_id", "zone_allowed"]
        )

    # build_map2 draws and clusters by the same marker coordinate created in main_pipeline2.py.
    # If an older JSON lacks marker fields, it falls back to raw projected lat/lon.
    if "marker_latitude" in df.columns and "marker_longitude" in df.columns:
        df["map_latitude"] = df["marker_latitude"].fillna(df["latitude"])
        df["map_longitude"] = df["marker_longitude"].fillna(df["longitude"])
    else:
        df["map_latitude"] = df["latitude"]
        df["map_longitude"] = df["longitude"]

    df = df.dropna(subset=["map_latitude", "map_longitude", "side"])
    debug_log(f"VOTES: accepted zone votes loaded for map = {len(df)}")
    return df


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
        tooltip=f"Single-frame free side: {side}",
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


def add_raw_votes_debug_layer(m: folium.Map, df_votes: pd.DataFrame) -> None:
    if not DRAW_RAW_ACCEPTED_VOTES_DEBUG or df_votes.empty:
        return
    group = folium.FeatureGroup(name="Debug: raw accepted single-frame votes", show=False)
    for _, row in df_votes.iterrows():
        folium.CircleMarker(
            location=[float(row["map_latitude"]), float(row["map_longitude"])],
            radius=2,
            color="black",
            fill=True,
            fill_color="yellow",
            fill_opacity=0.65,
            tooltip=f"frame={int(row['frame_id'])}, conf={float(row['confidence']):.2f}",
        ).add_to(group)
    group.add_to(m)


# ======================================================================
#                         MAP BUILDING
# ======================================================================


def build_map() -> None:
    reset_debug_log()
    zones_path, zones_geojson = load_parking_zones_geojson()
    tram_path = load_gps_trajectory()
    df_votes = load_single_frame_votes()
    traffic_events = load_traffic_events()

    center_lat = (LAT_MIN + LAT_MAX) / 2.0
    center_lon = (LON_MIN + LON_MAX) / 2.0
    m = folium.Map(location=[center_lat, center_lon], zoom_start=MAP_ZOOM_START, tiles=MAP_TILES)

    folium.PolyLine(
        [(p[0], p[1]) for p in tram_path],
        color="gray",
        weight=3,
        opacity=0.35,
        tooltip="Tram GPS path",
        name="Tram GPS path",
    ).add_to(m)

    add_parking_zones_to_map(m, zones_geojson, zones_path)
    add_raw_votes_debug_layer(m, df_votes)

    unknown_masks = {side: build_unknown_mask(tram_path, traffic_events, side) for side in ["left", "right"]}

    accepted_clusters_total = 0
    rejected_clusters_total = 0

    for side in ["left", "right"]:
        side_data = df_votes[df_votes["side"] == side].copy()
        color = "blue" if side == "left" else "purple"
        unknown_mask = unknown_masks[side]

        debug_log(f"SIDE={side}: accepted single-frame votes before clustering = {len(side_data)}")

        if side_data.empty:
            add_free_line(m, tram_path, 0, len(tram_path) - 1, side, unknown_mask=unknown_mask)
            add_unknown_line(m, tram_path, unknown_mask, side)
            continue

        coords = side_data[["map_latitude", "map_longitude"]].values.astype(float)
        clustering = DBSCAN(
            eps=SINGLE_FRAME_CLUSTER_EPS_METERS / EARTH_RADIUS_M,
            min_samples=SINGLE_FRAME_CLUSTER_MIN_SAMPLES,
        ).fit(np.radians(coords))

        unique_cars: List[Dict[str, Any]] = []
        labels = clustering.labels_
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue

            cluster_rows = side_data.iloc[np.where(labels == cluster_id)[0]].copy()
            vote_count = len(cluster_rows)
            frame_count = cluster_rows["frame_id"].nunique() if "frame_id" in cluster_rows.columns else vote_count
            span_m = geo_span_m(cluster_rows, "map_latitude", "map_longitude")
            avg_conf = float(pd.to_numeric(cluster_rows.get("confidence", pd.Series(dtype=float)), errors="coerce").mean())
            max_conf = float(pd.to_numeric(cluster_rows.get("confidence", pd.Series(dtype=float)), errors="coerce").max())

            center = cluster_rows[["map_latitude", "map_longitude"]].values.astype(float).mean(axis=0)
            idx = nearest_path_index(tram_path, center[0], center[1])

            reject_reasons = []
            if vote_count < SINGLE_FRAME_MIN_VOTES_PER_CLUSTER:
                reject_reasons.append(f"votes<{SINGLE_FRAME_MIN_VOTES_PER_CLUSTER}")
            if span_m > SINGLE_FRAME_MAX_CLUSTER_SPAN_M:
                reject_reasons.append(f"span>{SINGLE_FRAME_MAX_CLUSTER_SPAN_M:.1f}m")

            if reject_reasons:
                rejected_clusters_total += 1
                debug_log(
                    f"REJECT_CLUSTER: side={side}, cluster={cluster_id}, votes={vote_count}, "
                    f"frames={frame_count}, span={span_m:.2f}m, center=({center[0]:.8f},{center[1]:.8f}), "
                    f"reason={';'.join(reject_reasons)}"
                )
                if DRAW_REJECTED_SINGLE_FRAME_CLUSTERS_DEBUG:
                    folium.CircleMarker(
                        location=[float(center[0]), float(center[1])],
                        radius=4,
                        color="red",
                        fill=True,
                        fill_color="red",
                        fill_opacity=0.75,
                        tooltip=f"Rejected SF cluster {cluster_id}: {'; '.join(reject_reasons)}",
                    ).add_to(m)
                continue

            accepted_clusters_total += 1
            zone_names = sorted(set(str(v) for v in cluster_rows.get("zone_name", pd.Series(dtype=str)).dropna().values if str(v)))
            zone_text = ", ".join(zone_names) if zone_names else "unknown"

            unique_cars.append({"idx": idx, "coords": (float(center[0]), float(center[1])), "vote_count": vote_count})
            tooltip = (
                f"Single-frame occupied cluster #{cluster_id}<br>"
                f"side={side}<br>"
                f"votes={vote_count}, frames={frame_count}<br>"
                f"span={span_m:.2f} m<br>"
                f"avg_conf={avg_conf:.2f}, max_conf={max_conf:.2f}<br>"
                f"zone={zone_text}"
            )
            folium.CircleMarker(
                location=[float(center[0]), float(center[1])],
                radius=5,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.9,
                tooltip=tooltip,
            ).add_to(m)

            debug_log(
                f"ACCEPT_CLUSTER: side={side}, cluster={cluster_id}, votes={vote_count}, frames={frame_count}, "
                f"span={span_m:.2f}m, avg_conf={avg_conf:.3f}, center=({center[0]:.8f},{center[1]:.8f}), zone={zone_text}"
            )

        unique_cars.sort(key=lambda x: x["idx"])

        if not unique_cars:
            add_free_line(m, tram_path, 0, len(tram_path) - 1, side, unknown_mask=unknown_mask)
            add_unknown_line(m, tram_path, unknown_mask, side)
            continue

        # 1) Free gap before the first occupied cluster.
        first_car_idx = unique_cars[0]["idx"]
        start_gap_idx = find_index_at_dist(tram_path, first_car_idx, HALF_CAR, direction=-1)
        if start_gap_idx > 20:
            add_free_line(m, tram_path, 0, start_gap_idx, side, unknown_mask=unknown_mask)

        # 2) Free gaps between occupied clusters.
        for i in range(len(unique_cars) - 1):
            c1 = unique_cars[i]
            c2 = unique_cars[i + 1]
            dist_m = haversine(c1["coords"][0], c1["coords"][1], c2["coords"][0], c2["coords"][1])
            if (dist_m - AVG_CAR_LEN) >= REQUIRED_GAP:
                idx_s = find_index_at_dist(tram_path, c1["idx"], HALF_CAR, direction=1)
                idx_e = find_index_at_dist(tram_path, c2["idx"], HALF_CAR, direction=-1)
                add_free_line(m, tram_path, idx_s, idx_e, side, unknown_mask=unknown_mask)

        # 3) Free gap after the last occupied cluster.
        last_car_idx = unique_cars[-1]["idx"]
        end_gap_idx = find_index_at_dist(tram_path, last_car_idx, HALF_CAR, direction=1)
        if len(tram_path) - 1 > end_gap_idx + 20:
            add_free_line(m, tram_path, end_gap_idx, len(tram_path) - 1, side, unknown_mask=unknown_mask)

        add_unknown_line(m, tram_path, unknown_mask, side)

    folium.LayerControl(collapsed=False).add_to(m)

    OUTPUT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(OUTPUT_MAP_PATH))

    debug_log(f"SUMMARY: accepted_clusters={accepted_clusters_total}, rejected_clusters={rejected_clusters_total}")
    print(f"Single-frame map saved: {OUTPUT_MAP_PATH}")
    if DEBUG_SINGLE_FRAME_MAP:
        print(f"Single-frame debug log saved: {SINGLE_FRAME_MAP_DEBUG_LOG_PATH}")
    print(f"Single-frame accepted clusters: {accepted_clusters_total}; rejected clusters: {rejected_clusters_total}")


if __name__ == "__main__":
    build_map()
