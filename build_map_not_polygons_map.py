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
from typing import Dict, List, Tuple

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
    tram_path = load_gps_trajectory()
    df_cars = load_stationary_cars()
    traffic_events = load_traffic_events()

    center_lat = (LAT_MIN + LAT_MAX) / 2.0
    center_lon = (LON_MIN + LON_MAX) / 2.0
    m = folium.Map(location=[center_lat, center_lon], zoom_start=MAP_ZOOM_START, tiles=MAP_TILES)

    # Draw tram trajectory for orientation.
    folium.PolyLine(
        [(p[0], p[1]) for p in tram_path],
        color="gray",
        weight=3,
        opacity=0.35,
        tooltip="Tram GPS path",
    ).add_to(m)

    unknown_masks = {side: build_unknown_mask(tram_path, traffic_events, side) for side in ["left", "right"]}

    for side in ["left", "right"]:
        side_data = df_cars[df_cars["side"] == side]
        color = "blue" if side == "left" else "purple"
        unknown_mask = unknown_masks[side]

        if side_data.empty:
            add_free_line(m, tram_path, 0, len(tram_path) - 1, side, unknown_mask=unknown_mask)
            add_unknown_line(m, tram_path, unknown_mask, side)
            continue

        coords = side_data[["latitude", "longitude"]].values.astype(float)
        clustering = DBSCAN(eps=CLUSTER_EPS_METERS / EARTH_RADIUS_M, min_samples=CLUSTER_MIN_SAMPLES).fit(np.radians(coords))

        unique_cars = []
        labels = clustering.labels_
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:
                continue
            cluster_rows = side_data.iloc[np.where(labels == cluster_id)[0]]
            center = cluster_rows[["latitude", "longitude"]].values.astype(float).mean(axis=0)
            idx = nearest_path_index(tram_path, center[0], center[1])
            t_lat, t_lon, t_yaw = tram_path[idx]
            curb_pos = get_curb_pt(t_lat, t_lon, t_yaw, side)
            obs_count = len(cluster_rows)
            obj_count = cluster_rows["object_id"].nunique() if "object_id" in cluster_rows.columns else 1
            avg_conf = float(pd.to_numeric(cluster_rows.get("confidence", pd.Series(dtype=float)), errors="coerce").mean())

            unique_cars.append({"idx": idx, "coords": curb_pos, "obs_count": obs_count, "obj_count": obj_count})
            tooltip = (
                f"{side} parked car cluster #{cluster_id} | "
                f"observations={obs_count}, objects={obj_count}, avg_conf={avg_conf:.2f}"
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

    OUTPUT_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(OUTPUT_MAP_PATH))
    print(f"Map saved: {OUTPUT_MAP_PATH}")


if __name__ == "__main__":
    build_map()
