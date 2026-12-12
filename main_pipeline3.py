"""
Hybrid variant of the Python-only pipeline for 3D parking occupancy monitoring.

Main flow:
1) Read .avi videos from VIDEO_DIR in sorted order.
2) Run Cube R-CNN / Omni3D 3D detection.
3) Track objects across frames and save tracking-based stationary detections.
4) Independently save per-frame single-frame parking votes validated by GeoJSON zones.
5) build_map3.py intersects tracking clusters and single-frame clusters.
6) Save a separate hybrid processed video and hybrid JSON outputs.

Put videos into: data/raw/
Put model weights into: models/cubercnn_outdoor.pth
Put Omni3D/Cube R-CNN repository into: external/omni3d_repo/
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial import distance
from tqdm import tqdm


# ======================================================================
#                         GLOBAL SETTINGS
# ======================================================================

ROOT_DIR = Path(__file__).resolve().parent

# Input paths
VIDEO_DIR = ROOT_DIR / "data" / "raw"
TELEMETRY_DIR = ROOT_DIR / "data" / "telemetry"
CALIBRATION_FILE = ROOT_DIR / "data" / "calib" / "farImage.yml"
MODEL_WEIGHTS_PATH = ROOT_DIR / "models" / "cubercnn_outdoor.pth"
OMNI3D_REPO_PATH = ROOT_DIR / "external" / "omni3d_repo"
OMNI3D_CONFIG_PATH = OMNI3D_REPO_PATH / "configs" / "cubercnn_DLA34_FPN.yaml"

# Output paths
TRACKING_JSON_DB_PATH = ROOT_DIR / "data" / "json_db" / "hybrid_tracking_detections.json"
SINGLE_FRAME_JSON_PATH = ROOT_DIR / "data" / "json_db" / "hybrid_single_frame_votes.json"
# Backward-compatible alias used by helper functions inherited from main_pipeline2.py.
JSON_DB_PATH = SINGLE_FRAME_JSON_PATH
PROCESSED_VIDEO_PATH = ROOT_DIR / "outputs" / "final_processed_output_hybrid.mp4"
DYNAMIC_MAP_VIDEO_PATH = ROOT_DIR / "outputs" / "dynamic_parking_map_hybrid_output.mp4"
METRICS_PATH = ROOT_DIR / "outputs" / "hybrid_metrics.json"
BUILD_MAP_AFTER_PIPELINE = True

# Frame / video settings
VIDEO_EXTENSIONS = (".avi", ".mp4", ".mov", ".mkv")
START_FRAME_ID = 2284
# "episode_from_filename" is more accurate for files named like new.003.028.left.avi.
# "sequential_from_start" reproduces the old logic: START_FRAME_ID, then + number of read frames.
FRAME_ID_MODE = "episode_from_filename"
MAX_FRAMES_PER_VIDEO: Optional[int] = None  # e.g. 200 for quick tests, None for full video
SHOW_WINDOW = False
OUTPUT_FPS = 10.0

# Dynamic GPS debug map.
# This creates a second video with a top-down map-like view, so you can compare
# camera detections with projected GPS positions frame by frame.
CREATE_DYNAMIC_MAP_VIDEO = False
SHOW_DYNAMIC_MAP_WINDOW = False  # disabled in single-frame variant

# The debug map now follows the tram instead of showing the whole route at once.
# This makes the road stay near the center and gives a much stronger zoom.
DYNAMIC_MAP_WIDTH = 1280
DYNAMIC_MAP_HEIGHT = 720
DYNAMIC_MAP_ROUTE_MARGIN_METERS = 35.0  # used only if DYNAMIC_MAP_FOLLOW_TRAM = False
DYNAMIC_MAP_FOLLOW_TRAM = True
DYNAMIC_MAP_VIEW_FORWARD_METERS = 120.0
DYNAMIC_MAP_VIEW_BACK_METERS = 35.0
DYNAMIC_MAP_VIEW_SIDE_METERS = 60.0
DYNAMIC_MAP_ROAD_HALF_WIDTH_METERS = 14.0

# Points are intentionally small, otherwise close detections overlap and hide each other.
DYNAMIC_MAP_RECENT_RAW_FRAMES = 60
DYNAMIC_MAP_DRAW_RAW_CANDIDATES = True
DYNAMIC_MAP_DRAW_DUPLICATES = True
DYNAMIC_MAP_SHOW_POINT_LABELS = True
DYNAMIC_MAP_RAW_POINT_RADIUS = 2
DYNAMIC_MAP_DUP_POINT_RADIUS = 2
DYNAMIC_MAP_PARK_POINT_RADIUS = 3
DYNAMIC_MAP_TRAM_RADIUS = 5

# Camera / model settings
# If parsing CALIBRATION_FILE fails, this matrix is used. It matches farImage.yml from the original project.
CAMERA_K = np.array(
    [[1305.0, 0.0, 472.9], [0.0, 1305.0, 265.2], [0.0, 0.0, 1.0]], dtype=np.float32
)
INFERENCE_HEIGHT = 540
INFERENCE_WIDTH = 960
DEVICE = "auto"  # "auto", "cuda", "mps", or "cpu"
SCORE_THRESH_TEST = 0.25
NUM_CLASSES = 11
# Detect and draw all three working classes.
# Map/build_map still uses only vehicles (Car/Truck), while Person is saved/drawn but ignored for parking.
ALLOWED_CLASS_IDS = {0, 1, 6}

# Tracking / filtering settings
TRACKER_MAX_DISTANCE_M = 8.0
SMOOTHING = 0.3
MIN_OBJECT_Z_M = 0.5
STATIONARY_MIN_OBSERVATIONS = 3
LATERAL_OFFSET_METERS = 4.5
METERS_PER_DEGREE = 111132.0

# Parking corridor filter.
# These are camera-space X bands in meters. Negative X is left side, positive X is right side.
# If the corridor is too narrow/wide on the output video, tune these values first.
PARKING_BANDS_X_M = {
    "left": (-16.0, -13.0),
    "right": (13.0, 16.0),
}
PARKING_Z_MIN_M = 4.0
PARKING_Z_MAX_M = 60.0

# Map-save depth gate. The detector may see the same parked car far ahead and then again
# when the tram comes closer. Distant 3D depth is much noisier, so such observations are
# drawn on video but are not allowed to become final parked-car points on the map.
PARKING_MAP_Z_MIN_M = 7.0
PARKING_MAP_Z_MAX_M = 60.0

# Global world-coordinate deduplication. If two stationary parking observations are close
# on the map and on the same side, they are treated as the same physical car. When a closer
# observation appears later, old farther map points are demoted and the closer one remains.
GLOBAL_PARKING_DUPLICATE_RADIUS_M = 6.0
REPLACE_DUPLICATE_IF_CLOSER_M = 8.0

# Ground corridor visualization. y is camera-space vertical coordinate of the road plane.
# If 3D projection is not visible, the script also draws a 2D fallback corridor so the overlay is always visible.
GROUND_Y_CAM_M = 1.8
CORRIDOR_Z_MIN_M = 6.0
CORRIDOR_Z_MAX_M = 95.0
DRAW_CORRIDOR_OVERLAY = True
DRAW_CORRIDOR_FALLBACK_2D = True

# Stationary validation: object must be observed enough times and should not have a long GPS trail.
STATIC_MAX_GEO_SPAN_M = 24.0
STATIC_MAX_RECENT_RMSE_M = 14.0

# Remove duplicate 3D detections before tracker. This merges very close vehicle detections inside one frame.
PRETRACK_NMS_DISTANCE_M = 1.6

# Heavy traffic heuristic. If many vehicles are visible on one side and many of them are outside
# the parking corridor, this side is treated as occluded/unknown rather than confidently free.
HEAVY_TRAFFIC_SIDE_TOTAL_THRESHOLD = 8
HEAVY_TRAFFIC_ROAD_THRESHOLD = 6
TRAFFIC_EVENT_SAVE_EVERY_FRAMES = 10

# Visualization settings
PURPLE_BGR = (128, 0, 128)
PARKING_BGR = (0, 220, 0)
PARKING_FAR_BGR = (0, 200, 255)
ROAD_BGR = (0, 80, 255)
PERSON_BGR = (0, 255, 255)
CORRIDOR_LEFT_BGR = (255, 180, 0)
CORRIDOR_RIGHT_BGR = (0, 180, 255)
HEAVY_BGR = (0, 140, 255)
CLASS_MAP = {0: "Car", 1: "Truck", 6: "Person"}

# JSON DB settings
REWRITE_JSON_DB_ON_START = True
JSON_INDENT = 2

# Single-frame / GeoJSON parking-zone settings.
# This variant does not use object_id/tracking to decide occupancy. Every frame gives
# an independent vote, and build_map2.py later merges nearby votes into one cluster.
SINGLE_FRAME_REQUIRE_PARKING_CORRIDOR = True
SINGLE_FRAME_SAVE_REJECTED_ZONE_CANDIDATES = True
SINGLE_FRAME_ZONE_CHECK_MODE = "marker_or_raw"  # "marker", "raw", or "marker_or_raw"
SINGLE_FRAME_REQUIRE_GEOJSON_ZONE = True
SINGLE_FRAME_SKIP_HEAVY_TRAFFIC_SIDE = False

# User-drawn parking polygons. The first path is the recommended project location.
PARKING_ZONES_PATH = ROOT_DIR / "data" / "map" / "parking_allowed_zones.geojson"
PARKING_ZONES_FALLBACK_PATHS = [
    ROOT_DIR / "parking_allowed_zones.geojson",
    ROOT_DIR / "outputs" / "parking_allowed_zones.geojson",
]
PARKING_ZONE_REQUIRE_SIDE_MATCH = False

# The map marker is snapped to the curb line just like build_map.py/build_map2.py.
# This keeps the GeoJSON filter consistent with zones drawn on final_parking_map.html.
MAP_SIDE_OFFSET_METERS = 4.8



# ======================================================================
#                           DATA MODELS
# ======================================================================


@dataclass
class GpsEntry:
    grab_msec: int
    lat: float
    lon: float
    yaw: float


@dataclass
class FinalDetection:
    id: int
    created_at: str
    frame_id: int
    object_id: int
    class_id: int
    latitude: float
    longitude: float
    cam_x: float
    cam_z: float
    yaw: float
    is_stationary: bool
    side: str
    confidence: float
    rmse: float
    source_video: str
    is_parking_candidate: bool
    parking_side: str
    track_observations: int
    map_observations: int
    track_span_m: float
    in_parking_corridor: bool
    trusted_map_candidate: bool
    depth_filter_reason: str
    is_map_duplicate: bool
    duplicate_reason: str


@dataclass
class TrafficEvent:
    id: int
    created_at: str
    frame_id: int
    latitude: float
    longitude: float
    yaw: float
    side: str
    traffic_state: str
    vehicle_count: int
    road_count: int
    parking_count: int
    source_video: str



@dataclass
class SingleFrameParkingVote:
    id: int
    created_at: str
    frame_id: int
    detection_index: int
    class_id: int
    confidence: float
    source_video: str
    side: str
    cam_x: float
    cam_z: float
    yaw: float
    latitude: float
    longitude: float
    marker_latitude: float
    marker_longitude: float
    zone_check_latitude: float
    zone_check_longitude: float
    zone_allowed: bool
    zone_name: str
    zone_reason: str
    zone_check_mode: str
    in_parking_corridor: bool
    trusted_map_candidate: bool
    depth_filter_reason: str
    traffic_state_side: str


# ======================================================================
#                         JSON DATABASE
# ======================================================================


class JsonDetectionDB:
    """Small JSON file used as a temporary database instead of SQLite."""

    def __init__(self, path: Path, rewrite_on_start: bool = True) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if rewrite_on_start or not self.path.exists():
            self.data: Dict[str, Any] = {
                "meta": {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "description": "Temporary JSON database with projected parking detections",
                },
                "final_detections": [],
                "traffic_events": [],
            }
            self.flush()
        else:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self.data.setdefault("final_detections", [])
            self.data.setdefault("traffic_events", [])

    @property
    def detections(self) -> List[Dict[str, Any]]:
        return self.data["final_detections"]

    @property
    def traffic_events(self) -> List[Dict[str, Any]]:
        return self.data["traffic_events"]

    def next_id(self) -> int:
        return len(self.detections) + 1

    def insert(self, detection: FinalDetection) -> None:
        self.detections.append(asdict(detection))

    def next_traffic_id(self) -> int:
        return len(self.traffic_events) + 1

    def insert_traffic_event(self, event: TrafficEvent) -> None:
        self.traffic_events.append(asdict(event))

    def flush(self) -> None:
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=JSON_INDENT), encoding="utf-8"
        )

    def count_by_object_id(self, object_id: int) -> int:
        return sum(1 for row in self.detections if int(row["object_id"]) == int(object_id))

    def rows_by_object_id(self, object_id: int) -> List[Dict[str, Any]]:
        return [row for row in self.detections if int(row["object_id"]) == int(object_id)]

    def last_by_object_id(self, object_id: int) -> Optional[Dict[str, Any]]:
        rows = self.rows_by_object_id(object_id)
        if not rows:
            return None
        return max(rows, key=lambda row: int(row["frame_id"]))

    def find_near_stationary_parking_rows(
        self,
        lat: float,
        lon: float,
        side: str,
        class_id: int,
        max_radius_m: float = GLOBAL_PARKING_DUPLICATE_RADIUS_M,
    ) -> List[Tuple[int, Dict[str, Any], float]]:
        """Find already accepted parked-car rows that likely describe the same physical car."""
        matches: List[Tuple[int, Dict[str, Any], float]] = []
        if int(class_id) not in (0, 1):
            return matches

        for idx, row in enumerate(self.detections):
            try:
                if not bool(row.get("is_stationary", False)):
                    continue
                if not bool(row.get("is_parking_candidate", False)):
                    continue
                if str(row.get("side", "")) != str(side):
                    continue
                if int(row.get("class_id", -1)) not in (0, 1):
                    continue
                dist_m = calculate_rmse_m(lat, lon, float(row["latitude"]), float(row["longitude"]))
            except Exception:
                continue

            if dist_m <= max_radius_m:
                matches.append((idx, row, float(dist_m)))

        matches.sort(key=lambda item: item[2])
        return matches

    def demote_stationary_rows(self, indices: Iterable[int], reason: str) -> None:
        """Keep old diagnostic rows but remove them from the final map logic."""
        for idx in indices:
            if 0 <= int(idx) < len(self.detections):
                self.detections[int(idx)]["is_stationary"] = False
                self.detections[int(idx)]["is_map_duplicate"] = True
                self.detections[int(idx)]["duplicate_reason"] = reason




class JsonSingleFrameDB:
    """JSON database for single-frame parking votes."""

    def __init__(self, path: Path, rewrite_on_start: bool = True) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if rewrite_on_start or not self.path.exists():
            self.data: Dict[str, Any] = {
                "meta": {
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "description": "Single-frame parking votes. No object tracking is used for occupancy decisions.",
                    "mode": "single_frame_geojson_votes",
                },
                "single_frame_votes": [],
                "traffic_events": [],
            }
            self.flush()
        else:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            self.data.setdefault("single_frame_votes", [])
            self.data.setdefault("traffic_events", [])

    @property
    def votes(self) -> List[Dict[str, Any]]:
        return self.data["single_frame_votes"]

    @property
    def traffic_events(self) -> List[Dict[str, Any]]:
        return self.data["traffic_events"]

    def next_vote_id(self) -> int:
        return len(self.votes) + 1

    def insert_vote(self, vote: SingleFrameParkingVote) -> None:
        self.votes.append(asdict(vote))

    def next_traffic_id(self) -> int:
        return len(self.traffic_events) + 1

    def insert_traffic_event(self, event: TrafficEvent) -> None:
        self.traffic_events.append(asdict(event))

    def flush(self) -> None:
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=JSON_INDENT), encoding="utf-8"
        )


# ======================================================================
#                       TELEMETRY LOADING
# ======================================================================


class TelemetryStore:
    def __init__(self) -> None:
        self.cam_sync_map: Dict[int, int] = {}
        self.episode_start_frame: Dict[str, int] = {}
        self.gps_log: List[GpsEntry] = []

    def load_all(self, telemetry_dir: Path) -> None:
        self.cam_sync_map.clear()
        self.episode_start_frame.clear()
        self.gps_log.clear()

        telemetry_dir = Path(telemetry_dir)
        files = sorted(telemetry_dir.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No .csv telemetry files found in: {telemetry_dir}")

        print("=== Loading telemetry ===")
        for file in files:
            name = file.name.lower()
            if name.startswith("cam"):
                self._load_cam_file(file)
            elif name.startswith("gps"):
                self._load_gps_file(file)

        if not self.cam_sync_map:
            raise RuntimeError("cam*.csv was not loaded or has no valid grabNumber/grabMsec rows")
        if not self.gps_log:
            raise RuntimeError("gps*.csv was not loaded or has no valid GPS rows")

        self.gps_log.sort(key=lambda x: x.grab_msec)
        print(f"Telemetry summary: frames synced = {len(self.cam_sync_map)}, GPS points = {len(self.gps_log)}")
        print(f"Episode starts loaded: {len(self.episode_start_frame)}")

    def _load_cam_file(self, path: Path) -> None:
        count = 0
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    frame_id = int(float(row["grabNumber"]))
                    grab_msec = int(float(row["grabMsec"]))
                    episode = str(row.get("episode", "")).strip()
                except Exception:
                    continue
                self.cam_sync_map[frame_id] = grab_msec
                if episode and episode not in self.episode_start_frame:
                    self.episode_start_frame[episode] = frame_id
                elif episode:
                    self.episode_start_frame[episode] = min(self.episode_start_frame[episode], frame_id)
                count += 1
        print(f"✓ cam telemetry: {path.name} ({count} rows)")

    def _load_gps_file(self, path: Path) -> None:
        count = 0
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    lat = float(row["nord"])
                    lon = float(row["east"])
                    yaw = float(row["yaw"])
                    grab_msec = int(float(row["grabMsec"]))
                except Exception:
                    continue
                self.gps_log.append(GpsEntry(grab_msec=grab_msec, lat=lat, lon=lon, yaw=yaw))
                count += 1
        print(f"✓ GPS telemetry: {path.name} ({count} rows)")

    def find_closest_gps(self, target_msec: int) -> GpsEntry:
        # The original Go version does a full scan. Here binary search is used, but the result is equivalent.
        if not self.gps_log:
            return GpsEntry(grab_msec=0, lat=0.0, lon=0.0, yaw=0.0)

        lo, hi = 0, len(self.gps_log)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.gps_log[mid].grab_msec < target_msec:
                lo = mid + 1
            else:
                hi = mid

        candidates = []
        if lo < len(self.gps_log):
            candidates.append(self.gps_log[lo])
        if lo > 0:
            candidates.append(self.gps_log[lo - 1])
        return min(candidates, key=lambda e: abs(e.grab_msec - target_msec))


# ======================================================================
#                       GEOMETRY / PROJECTION
# ======================================================================


def project_to_world(gps: GpsEntry, x_cam: float, z_cam: float) -> Tuple[float, float]:
    """Camera-space x/z -> WGS84 latitude/longitude. Ported from backend_service/geo/transform.go."""
    angle = gps.yaw
    world_x = x_cam * math.cos(angle) - z_cam * math.sin(angle)
    world_y = x_cam * math.sin(angle) + z_cam * math.cos(angle)

    final_lat = gps.lat + (world_y / METERS_PER_DEGREE)
    final_lon = gps.lon + (world_x / (METERS_PER_DEGREE * math.cos(math.radians(gps.lat))))
    return final_lat, final_lon


def calculate_rmse_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return math.sqrt((lat1 - lat2) ** 2 + (lon1 - lon2) ** 2) * METERS_PER_DEGREE



# ======================================================================
#                     GEOJSON PARKING ZONE HELPERS
# ======================================================================


def resolve_parking_zones_path() -> Optional[Path]:
    candidates = [PARKING_ZONES_PATH] + list(PARKING_ZONES_FALLBACK_PATHS)
    for path in candidates:
        if Path(path).exists():
            return Path(path)
    return None


def extract_parking_zone_polygons(feature: Dict[str, Any]) -> List[List[List[List[float]]]]:
    """Return list of polygons, where polygon = list of GeoJSON rings [lon, lat]."""
    geometry = feature.get("geometry", {}) or {}
    geom_type = geometry.get("type")
    coords = geometry.get("coordinates", [])
    if geom_type == "Polygon":
        return [coords]
    if geom_type == "MultiPolygon":
        return list(coords)
    return []


def load_parking_zones() -> Tuple[Optional[Path], List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    path = resolve_parking_zones_path()
    if path is None:
        if SINGLE_FRAME_REQUIRE_GEOJSON_ZONE:
            raise FileNotFoundError(
                "Parking zones GeoJSON not found. Put it into data/map/parking_allowed_zones.geojson "
                "or next to main_pipeline2.py as parking_allowed_zones.geojson."
            )
        print("! Parking zones GeoJSON not found; zone filtering will be skipped")
        return None, [], None

    data = json.loads(path.read_text(encoding="utf-8"))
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
        zones.append(
            {
                "index": i,
                "name": str(props.get("name", f"parking_zone_{i + 1:02d}")),
                "side": str(props.get("side", "any")).lower(),
                "buffer_m": float(props.get("buffer_m", 0.0) or 0.0),
                "polygons": polygons,
            }
        )

    if SINGLE_FRAME_REQUIRE_GEOJSON_ZONE and not zones:
        raise RuntimeError(f"Parking zones GeoJSON was loaded from {path}, but it has no usable Polygon/MultiPolygon features")

    print(f"Loaded parking zones: {len(zones)} from {path}")
    return path, zones, data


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


def ring_lonlat_to_xy(ring_lonlat: List[List[float]], ref_lat: float, ref_lon: float) -> List[Tuple[float, float]]:
    ring_xy: List[Tuple[float, float]] = []
    for coord in ring_lonlat:
        if len(coord) < 2:
            continue
        lon, lat = float(coord[0]), float(coord[1])
        ring_xy.append(geo_to_xy_m(lat, lon, ref_lat, ref_lon))
    if len(ring_xy) >= 2:
        if abs(ring_xy[0][0] - ring_xy[-1][0]) < 1e-9 and abs(ring_xy[0][1] - ring_xy[-1][1]) < 1e-9:
            ring_xy = ring_xy[:-1]
    return ring_xy


def point_in_parking_zones(
    lat: float,
    lon: float,
    side: str,
    zones: List[Dict[str, Any]],
    ref_lat: float,
    ref_lon: float,
) -> Tuple[bool, str, str]:
    if not zones:
        return (not SINGLE_FRAME_REQUIRE_GEOJSON_ZONE), "no_parking_zones_loaded", ""

    px, py = geo_to_xy_m(lat, lon, ref_lat, ref_lon)
    point_side = str(side).lower()
    nearest_dist_m = float("inf")
    nearest_zone_name = ""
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

            inside_hole = False
            for hole in polygon[1:]:
                hole_xy = ring_lonlat_to_xy(hole, ref_lat, ref_lon)
                if len(hole_xy) >= 3 and point_in_ring_xy(px, py, hole_xy):
                    inside_hole = True
                    break

            if inside_outer and not inside_hole:
                name = str(zone.get("name", "parking_zone"))
                return True, f"inside_zone:{name}", name

            if dist_to_outer <= buffer_m:
                name = str(zone.get("name", "parking_zone"))
                return True, f"near_zone_with_buffer:{name}:dist={dist_to_outer:.2f}m:buffer={buffer_m:.2f}m", name

    return False, f"outside_allowed_parking_zones:nearest={nearest_zone_name}:side={nearest_zone_side}:dist={nearest_dist_m:.2f}m", nearest_zone_name


def get_curb_pt_for_map(t_lat: float, t_lon: float, t_yaw: float, side: str) -> Tuple[float, float]:
    angle = float(t_yaw) + (math.pi / 2.0 if side == "right" else -math.pi / 2.0)
    dist_lat = (MAP_SIDE_OFFSET_METERS / METERS_PER_DEGREE) * math.cos(angle)
    dist_lon = (MAP_SIDE_OFFSET_METERS / (METERS_PER_DEGREE * math.cos(math.radians(float(t_lat))))) * math.sin(angle)
    return float(t_lat) + dist_lat, float(t_lon) + dist_lon


def nearest_path_index_for_map(tram_path: np.ndarray, lat: float, lon: float) -> int:
    if tram_path is None or len(tram_path) == 0:
        return 0
    dists_sq = np.sum((tram_path[:, :2] - np.array([float(lat), float(lon)])) ** 2, axis=1)
    return int(np.argmin(dists_sq))


def make_tram_path_for_map(telemetry: TelemetryStore) -> np.ndarray:
    return np.array([[p.lat, p.lon, p.yaw] for p in telemetry.gps_log], dtype=float)


def snap_detection_to_map_marker(tram_path: np.ndarray, lat: float, lon: float, side: str) -> Tuple[float, float]:
    if tram_path is None or len(tram_path) == 0:
        return float(lat), float(lon)
    idx = nearest_path_index_for_map(tram_path, lat, lon)
    t_lat, t_lon, t_yaw = tram_path[idx]
    return get_curb_pt_for_map(t_lat, t_lon, t_yaw, side)


# ======================================================================
#                       DYNAMIC DEBUG MAP VIDEO
# ======================================================================


class DynamicMapRenderer:
    """
    Lightweight OpenCV top-down map renderer.

    It does not use online map tiles. It draws the GPS route in local meters and then
    dynamically adds projected parked-car points from the JSON database. This is made
    specifically for visual debugging: open final_processed_output.mp4 and
    dynamic_parking_map_output.mp4 side by side and compare the same moment in time.
    """

    def __init__(self, telemetry: TelemetryStore, output_path: Path, fps: float) -> None:
        self.output_path = output_path
        self.width = int(DYNAMIC_MAP_WIDTH)
        self.height = int(DYNAMIC_MAP_HEIGHT)
        self.fps = float(fps)

        if not telemetry.gps_log:
            raise RuntimeError("Dynamic map cannot be created: GPS log is empty")

        # Reference point near the trajectory center keeps local coordinates numerically stable.
        self.ref_lat = float(np.mean([p.lat for p in telemetry.gps_log]))
        self.ref_lon = float(np.mean([p.lon for p in telemetry.gps_log]))

        self.route_xy = np.array(
            [self.latlon_to_xy(p.lat, p.lon) for p in telemetry.gps_log],
            dtype=np.float32,
        )
        self.route_yaw = np.array([float(p.yaw) for p in telemetry.gps_log], dtype=np.float32)

        min_x = float(np.min(self.route_xy[:, 0])) - DYNAMIC_MAP_ROUTE_MARGIN_METERS
        max_x = float(np.max(self.route_xy[:, 0])) + DYNAMIC_MAP_ROUTE_MARGIN_METERS
        min_y = float(np.min(self.route_xy[:, 1])) - DYNAMIC_MAP_ROUTE_MARGIN_METERS
        max_y = float(np.max(self.route_xy[:, 1])) + DYNAMIC_MAP_ROUTE_MARGIN_METERS

        # Avoid zero-size bounds.
        if abs(max_x - min_x) < 1.0:
            max_x += 1.0
            min_x -= 1.0
        if abs(max_y - min_y) < 1.0:
            max_y += 1.0
            min_y -= 1.0

        self.min_x = min_x
        self.max_x = max_x
        self.min_y = min_y
        self.max_y = max_y

        scale_x = (self.width - 80) / max(1.0, self.max_x - self.min_x)
        scale_y = (self.height - 80) / max(1.0, self.max_y - self.min_y)
        self.static_scale = float(min(scale_x, scale_y))
        self.scale = self.static_scale

        # Per-frame follow view state. When DYNAMIC_MAP_FOLLOW_TRAM is enabled, xy_to_px()
        # uses the current tram GPS as the origin and rotates the map so the tram heading
        # points upward. This keeps the road centered and zoomed-in in the output video.
        self.current_view_gps: Optional[GpsEntry] = None
        self.current_view_scale = self.static_scale
        self.current_center_x = self.width // 2
        self.current_center_y = self.height // 2
        self.plot_top = 132
        self.plot_bottom = self.height - 22
        self.plot_left = 22
        self.plot_right = self.width - 22

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.output_path.exists():
            self.output_path.unlink()
            print(f"Removed old dynamic map video: {self.output_path}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, (self.width, self.height))

        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open dynamic map video writer: {self.output_path}")

    def latlon_to_xy(self, lat: float, lon: float) -> Tuple[float, float]:
        x = (float(lon) - self.ref_lon) * METERS_PER_DEGREE * math.cos(math.radians(self.ref_lat))
        y = (float(lat) - self.ref_lat) * METERS_PER_DEGREE
        return float(x), float(y)

    def _set_view(self, gps: Optional[GpsEntry]) -> None:
        self.current_view_gps = gps if DYNAMIC_MAP_FOLLOW_TRAM else None
        if self.current_view_gps is None:
            self.current_view_scale = self.static_scale
            self.scale = self.static_scale
            self.current_center_x = self.width // 2
            self.current_center_y = self.height // 2
            return

        usable_w = max(1, self.plot_right - self.plot_left)
        usable_h = max(1, self.plot_bottom - self.plot_top)
        scale_x = usable_w / max(1.0, 2.0 * float(DYNAMIC_MAP_VIEW_SIDE_METERS))
        scale_y = usable_h / max(1.0, float(DYNAMIC_MAP_VIEW_FORWARD_METERS) + float(DYNAMIC_MAP_VIEW_BACK_METERS))
        self.current_view_scale = float(min(scale_x, scale_y))
        self.scale = self.current_view_scale
        self.current_center_x = self.width // 2
        # Put the tram a bit lower than center, so the viewer sees more road ahead.
        self.current_center_y = int(self.plot_bottom - float(DYNAMIC_MAP_VIEW_BACK_METERS) * self.current_view_scale)

    def xy_to_px(self, x: float, y: float) -> Tuple[int, int]:
        if DYNAMIC_MAP_FOLLOW_TRAM and self.current_view_gps is not None:
            x0, y0 = self.latlon_to_xy(self.current_view_gps.lat, self.current_view_gps.lon)
            dx = float(x) - x0
            dy = float(y) - y0
            yaw = float(self.current_view_gps.yaw)

            # World axes: x=east, y=north. The same convention as project_to_world() is used.
            right_x, right_y = math.cos(yaw), math.sin(yaw)
            forward_x, forward_y = -math.sin(yaw), math.cos(yaw)
            lateral_m = dx * right_x + dy * right_y
            forward_m = dx * forward_x + dy * forward_y

            px = int(self.current_center_x + lateral_m * self.current_view_scale)
            py = int(self.current_center_y - forward_m * self.current_view_scale)
            return px, py

        px = int(40 + (float(x) - self.min_x) * self.static_scale)
        py = int(self.height - 40 - (float(y) - self.min_y) * self.static_scale)
        return px, py

    def latlon_to_px(self, lat: float, lon: float) -> Tuple[int, int]:
        x, y = self.latlon_to_xy(lat, lon)
        return self.xy_to_px(x, y)

    def _nearest_route_index(self, gps: GpsEntry) -> int:
        xy = np.array(self.latlon_to_xy(gps.lat, gps.lon), dtype=np.float32)
        dists = np.sum((self.route_xy - xy) ** 2, axis=1)
        return int(np.argmin(dists))

    def _draw_route(self, img: np.ndarray, gps: Optional[GpsEntry]) -> None:
        if len(self.route_xy) >= 2:
            pts = np.array([self.xy_to_px(x, y) for x, y in self.route_xy], dtype=np.int32)

            # A wide road strip under the trajectory makes it much easier to compare
            # projected car points with the tram route. Thickness is in meters, then
            # converted to pixels using the current zoom.
            road_thickness = max(22, int(2.0 * float(DYNAMIC_MAP_ROAD_HALF_WIDTH_METERS) * self.current_view_scale))
            cv2.polylines(img, [pts], False, (224, 224, 224), road_thickness)
            cv2.polylines(img, [pts], False, (120, 120, 120), 2)

        if gps is None:
            return

        current_idx = self._nearest_route_index(gps)
        if current_idx >= 2:
            passed_pts = np.array([self.xy_to_px(x, y) for x, y in self.route_xy[: current_idx + 1]], dtype=np.int32)
            cv2.polylines(img, [passed_pts], False, (255, 120, 60), max(4, int(1.1 * self.current_view_scale)))

        tram_px = self.latlon_to_px(gps.lat, gps.lon)
        tram_radius = int(DYNAMIC_MAP_TRAM_RADIUS)
        cv2.circle(img, tram_px, tram_radius, (255, 0, 0), -1)
        cv2.circle(img, tram_px, tram_radius + 3, (255, 255, 255), 2)

        # Same forward direction convention as project_to_world(): z_cam contributes
        # world_x=-z*sin(yaw), world_y=z*cos(yaw).
        arrow_m = 14.0
        dx = -math.sin(float(gps.yaw)) * arrow_m
        dy = math.cos(float(gps.yaw)) * arrow_m
        x0, y0 = self.latlon_to_xy(gps.lat, gps.lon)
        arrow_end = self.xy_to_px(x0 + dx, y0 + dy)
        cv2.arrowedLine(img, tram_px, arrow_end, (255, 0, 0), 2, tipLength=0.35)

    def _stationary_rows(self, db: JsonDetectionDB) -> List[Dict[str, Any]]:
        rows = []
        for row in db.detections:
            try:
                if int(row.get("class_id", -1)) not in (0, 1):
                    continue
                if not bool(row.get("is_stationary", False)):
                    continue
                if not bool(row.get("is_parking_candidate", False)):
                    continue
                if bool(row.get("is_map_duplicate", False)):
                    continue
                rows.append(row)
            except Exception:
                continue
        return rows

    def _recent_raw_rows(self, db: JsonDetectionDB, frame_id: int) -> List[Dict[str, Any]]:
        if not DYNAMIC_MAP_DRAW_RAW_CANDIDATES:
            return []
        rows = []
        start_frame = int(frame_id) - int(DYNAMIC_MAP_RECENT_RAW_FRAMES)
        for row in db.detections:
            try:
                row_frame = int(row.get("frame_id", -1))
                if row_frame < start_frame or row_frame > int(frame_id):
                    continue
                if int(row.get("class_id", -1)) not in (0, 1):
                    continue
                if not bool(row.get("trusted_map_candidate", row.get("is_parking_candidate", False))):
                    continue
                if bool(row.get("is_stationary", False)):
                    continue
                rows.append(row)
            except Exception:
                continue
        return rows

    def _duplicate_rows(self, db: JsonDetectionDB, frame_id: int) -> List[Dict[str, Any]]:
        if not DYNAMIC_MAP_DRAW_DUPLICATES:
            return []
        rows = []
        start_frame = int(frame_id) - int(DYNAMIC_MAP_RECENT_RAW_FRAMES)
        for row in db.detections:
            try:
                row_frame = int(row.get("frame_id", -1))
                if row_frame < start_frame or row_frame > int(frame_id):
                    continue
                if not bool(row.get("is_map_duplicate", False)):
                    continue
                rows.append(row)
            except Exception:
                continue
        return rows

    def _draw_rows(self, img: np.ndarray, rows: List[Dict[str, Any]], color: Tuple[int, int, int], radius: int, label: str) -> None:
        for row in rows:
            try:
                px = self.latlon_to_px(float(row["latitude"]), float(row["longitude"]))
                radius = max(1, int(radius))
                cv2.circle(img, px, radius, color, -1)
                cv2.circle(img, px, radius + 1, (255, 255, 255), 1)

                # Labels are useful for debugging, but they overlap badly when many points
                # fall close to each other. Keep them disabled by default.
                if DYNAMIC_MAP_SHOW_POINT_LABELS:
                    object_id = int(row.get("object_id", -1))
                    side = str(row.get("side", "?"))
                    cam_z = float(row.get("cam_z", 0.0))
                    text = f"{label}#{object_id} {side[0].upper()} z={cam_z:.0f}"
                    cv2.putText(img, text, (px[0] + 5, px[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.30, color, 1)
            except Exception:
                continue

    def render(self, frame_id: int, gps: Optional[GpsEntry], db: JsonDetectionDB, source_video: str, total_saved: int) -> np.ndarray:
        self._set_view(gps)
        img = np.full((self.height, self.width, 3), 245, dtype=np.uint8)

        self._draw_route(img, gps)

        raw_rows = self._recent_raw_rows(db, frame_id)
        dup_rows = self._duplicate_rows(db, frame_id)
        stationary_rows = self._stationary_rows(db)

        # Draw weaker diagnostic points first, accepted parked cars last.
        self._draw_rows(img, raw_rows, (0, 180, 255), DYNAMIC_MAP_RAW_POINT_RADIUS, "cand")
        self._draw_rows(img, dup_rows, (0, 0, 255), DYNAMIC_MAP_DUP_POINT_RADIUS, "dup")
        self._draw_rows(img, stationary_rows, (0, 150, 0), DYNAMIC_MAP_PARK_POINT_RADIUS, "park")

        cv2.rectangle(img, (8, 8), (self.width - 8, 118), (255, 255, 255), -1)
        cv2.rectangle(img, (8, 8), (self.width - 8, 118), (180, 180, 180), 1)

        title = "Dynamic GPS debug map: tram trajectory + projected parked cars"
        cv2.putText(img, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2)
        cv2.putText(
            img,
            f"frame={frame_id} | video={source_video} | saved_rows={total_saved} | accepted_parked={len(stationary_rows)}",
            (18, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 0, 0),
            1,
        )
        if gps is not None:
            cv2.putText(
                img,
                f"tram lat={gps.lat:.6f}, lon={gps.lon:.6f}, yaw={gps.yaw:.3f} | scale={self.scale:.2f}px/m",
                (18, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 0, 0),
                1,
            )

        legend_y = 105
        cv2.circle(img, (22, legend_y), 5, (255, 0, 0), -1)
        cv2.putText(img, "tram", (34, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        cv2.circle(img, (100, legend_y), 5, (0, 150, 0), -1)
        cv2.putText(img, "accepted parked", (112, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        cv2.circle(img, (245, legend_y), 4, (0, 180, 255), -1)
        cv2.putText(img, "recent candidate", (257, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
        cv2.circle(img, (390, legend_y), 4, (0, 0, 255), -1)
        cv2.putText(img, "duplicate/rejected", (402, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)

        return img

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def release(self) -> None:
        self.writer.release()


# ======================================================================
#                         DETECTION / TRACKING
# ======================================================================


def refine_class(cls_id: int, dims: Iterable[float]) -> int:
    h, w, l = [float(x) for x in dims]
    if l > 6.2 or h > 2.1:
        return 1  # truck
    if l < 2.0 or w < 0.9:
        return 6  # person / small object
    if h < 2.0 and l < 6.0:
        return 0  # car
    return int(cls_id)


class Simple3DTracker:
    def __init__(self, max_distance: float = TRACKER_MAX_DISTANCE_M) -> None:
        self.next_id = 0
        self.objects: Dict[int, Dict[str, Any]] = {}
        self.max_distance = max_distance

    def update(self, detections: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        if not detections:
            self.objects = {}
            return {}

        input_centers = np.array([d["center"] for d in detections], dtype=np.float32)

        if not self.objects:
            new_objects: Dict[int, Dict[str, Any]] = {}
            for d in detections:
                new_objects[self.next_id] = {**d}
                self.next_id += 1
            self.objects = new_objects
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_centers = np.array([self.objects[oid]["center"] for oid in obj_ids], dtype=np.float32)
        dist_matrix = distance.cdist(obj_centers, input_centers)
        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        new_objects: Dict[int, Dict[str, Any]] = {}

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue

            obj_id = obj_ids[row]
            smoothed_center = (
                (1.0 - SMOOTHING) * np.array(self.objects[obj_id]["center"], dtype=np.float32)
                + SMOOTHING * np.array(detections[col]["center"], dtype=np.float32)
            )
            new_objects[obj_id] = {
                "center": smoothed_center,
                "dims": detections[col]["dims"],
                "yaw": detections[col]["yaw"],
                "cls": detections[col]["cls"],
                "conf": detections[col]["conf"],
            }
            used_rows.add(row)
            used_cols.add(col)

        for i, det in enumerate(detections):
            if i not in used_cols:
                new_objects[self.next_id] = {**det}
                self.next_id += 1

        self.objects = new_objects
        return self.objects


def get_3d_corners(center: np.ndarray, dims: np.ndarray, yaw: float) -> np.ndarray:
    h, w, l = [float(x) for x in dims]
    x, y, z = [float(v) for v in center]
    base_y = y + h / 2.0
    rot = np.array(
        [[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]],
        dtype=np.float32,
    )
    pts = np.array(
        [
            [w / 2, 0, l / 2], [w / 2, 0, -l / 2], [-w / 2, 0, -l / 2], [-w / 2, 0, l / 2],
            [w / 2, -h, l / 2], [w / 2, -h, -l / 2], [-w / 2, -h, -l / 2], [-w / 2, -h, l / 2],
        ],
        dtype=np.float32,
    )
    return np.dot(rot, pts.T).T + np.array([x, base_y, z], dtype=np.float32)


def project_to_2d(pts_3d: np.ndarray, k_matrix: np.ndarray) -> np.ndarray:
    pts_2d = np.dot(k_matrix, pts_3d.T).T
    pts_2d[:, 0] /= pts_2d[:, 2] + 1e-6
    pts_2d[:, 1] /= pts_2d[:, 2] + 1e-6
    return pts_2d[:, :2].astype(np.int32)


def draw_visuals(img: np.ndarray, pts_2d: np.ndarray, label: str, dist_m: float, color: Tuple[int, int, int] = PURPLE_BGR) -> None:
    for i in range(4):
        cv2.line(img, tuple(pts_2d[i]), tuple(pts_2d[(i + 1) % 4]), color, 2)
        cv2.line(img, tuple(pts_2d[i + 4]), tuple(pts_2d[(i + 1) % 4 + 4]), color, 2)
        cv2.line(img, tuple(pts_2d[i]), tuple(pts_2d[i + 4]), color, 2)
    cv2.putText(
        img,
        f"{label} {dist_m:.1f}m",
        (int(pts_2d[4][0]), int(pts_2d[4][1]) - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        2,
    )


def is_vehicle_class(cls_id: int) -> bool:
    return int(cls_id) in (0, 1)


def parking_candidate_info(obj: Dict[str, Any]) -> Tuple[bool, str]:
    """Checks whether a tracked/detected vehicle lies inside the side parking corridor."""
    cls_id = int(obj.get("cls", -1))
    cam_x = float(obj["center"][0])
    cam_z = float(obj["center"][2])
    side = "left" if cam_x < 0 else "right"

    if not is_vehicle_class(cls_id):
        return False, side
    if not (PARKING_Z_MIN_M <= cam_z <= PARKING_Z_MAX_M):
        return False, side

    x_min, x_max = PARKING_BANDS_X_M[side]
    return bool(x_min <= cam_x <= x_max), side


def parking_map_candidate_info(obj: Dict[str, Any]) -> Tuple[bool, str, bool, str]:
    """
    Returns whether the object is trusted enough to become a final map point.

    A car can be drawn as PARK on the video when it is inside the corridor, but it is saved
    as a final parked-car map candidate only when it is not too far from the tram. This
    avoids the common duplicate case: the same parked car is first detected far ahead and
    then detected again when the tram approaches it.
    """
    in_corridor, side = parking_candidate_info(obj)
    cam_z = float(obj["center"][2])

    if not in_corridor:
        return False, side, False, "not_in_parking_corridor"
    if cam_z < PARKING_MAP_Z_MIN_M:
        return False, side, True, "too_close_for_map"
    if cam_z > PARKING_MAP_Z_MAX_M:
        return False, side, True, "too_far_for_map"
    return True, side, True, "trusted_for_map"


def draw_alpha_polygon(img: np.ndarray, pts: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.22) -> None:
    if pts is None or len(pts) < 3:
        return
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts.astype(np.int32)], color)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, dst=img)
    cv2.polylines(img, [pts.astype(np.int32)], True, color, 2)


def _project_ground_polygon(x_min: float, x_max: float, z_min: float, z_max: float, k_matrix: np.ndarray) -> np.ndarray:
    pts_3d = np.array(
        [[x_min, GROUND_Y_CAM_M, z_min], [x_max, GROUND_Y_CAM_M, z_min],
         [x_max, GROUND_Y_CAM_M, z_max], [x_min, GROUND_Y_CAM_M, z_max]],
        dtype=np.float32,
    )
    return project_to_2d(pts_3d, k_matrix)


def _polygon_has_visible_part(pts: np.ndarray, width: int, height: int, margin: int = 80) -> bool:
    if pts is None or len(pts) == 0:
        return False
    xs = pts[:, 0]
    ys = pts[:, 1]
    return bool(np.any((xs >= -margin) & (xs <= width + margin) & (ys >= -margin) & (ys <= height + margin)))


def _draw_corridor_2d_fallback(img: np.ndarray) -> None:
    h, w = img.shape[:2]
    left_pts = np.array(
        [[0.02 * w, 0.55 * h], [0.36 * w, 0.48 * h], [0.43 * w, 0.98 * h], [0.02 * w, 0.98 * h]],
        dtype=np.int32,
    )
    right_pts = np.array(
        [[0.64 * w, 0.48 * h], [0.98 * w, 0.55 * h], [0.98 * w, 0.98 * h], [0.57 * w, 0.98 * h]],
        dtype=np.int32,
    )
    draw_alpha_polygon(img, left_pts, CORRIDOR_LEFT_BGR, alpha=0.18)
    draw_alpha_polygon(img, right_pts, CORRIDOR_RIGHT_BGR, alpha=0.18)
    cv2.putText(img, "LEFT PARKING CORRIDOR 2D", tuple(left_pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, CORRIDOR_LEFT_BGR, 2)
    cv2.putText(img, "RIGHT PARKING CORRIDOR 2D", tuple(right_pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.55, CORRIDOR_RIGHT_BGR, 2)


def draw_parking_corridor_overlay(img: np.ndarray, k_matrix: np.ndarray) -> None:
    """Draws the parking corridor on the output frame before detections are drawn."""
    if not DRAW_CORRIDOR_OVERLAY:
        return

    h, w = img.shape[:2]
    any_visible = False
    for side, color in (("left", CORRIDOR_LEFT_BGR), ("right", CORRIDOR_RIGHT_BGR)):
        x_min, x_max = PARKING_BANDS_X_M[side]
        pts = _project_ground_polygon(x_min, x_max, CORRIDOR_Z_MIN_M, CORRIDOR_Z_MAX_M, k_matrix)
        if _polygon_has_visible_part(pts, w, h):
            any_visible = True
            draw_alpha_polygon(img, pts, color, alpha=0.20)
            label_pos = tuple(pts[0])
            cv2.putText(img, f"{side.upper()} PARKING CORRIDOR", label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # Draw a few cross-lines on the ground, so it is clear that the band lies on the road plane.
            for z in np.linspace(CORRIDOR_Z_MIN_M, CORRIDOR_Z_MAX_M, 6):
                line_3d = np.array([[x_min, GROUND_Y_CAM_M, z], [x_max, GROUND_Y_CAM_M, z]], dtype=np.float32)
                line_2d = project_to_2d(line_3d, k_matrix)
                cv2.line(img, tuple(line_2d[0]), tuple(line_2d[1]), color, 1)

    if not any_visible and DRAW_CORRIDOR_FALLBACK_2D:
        _draw_corridor_2d_fallback(img)


def get_detection_draw_style(obj: Dict[str, Any]) -> Tuple[str, Tuple[int, int, int]]:
    cls_id = int(obj.get("cls", -1))
    label = CLASS_MAP.get(cls_id, "Object")
    if cls_id == 6:
        return label, PERSON_BGR

    trusted_map_candidate, _, in_corridor, depth_reason = parking_map_candidate_info(obj)
    if trusted_map_candidate:
        return label + " PARK MAP", PARKING_BGR
    if in_corridor and depth_reason == "too_far_for_map":
        return label + " PARK FAR", PARKING_FAR_BGR
    if in_corridor and depth_reason == "too_close_for_map":
        return label + " PARK NEAR", PARKING_FAR_BGR
    return label + " ROAD", ROAD_BGR


def deduplicate_detections_pretrack(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Simple 3D NMS before tracker: close vehicle centers are merged, best confidence remains."""
    if len(detections) <= 1:
        return detections

    order = sorted(range(len(detections)), key=lambda i: float(detections[i].get("conf", 0.0)), reverse=True)
    kept: List[int] = []
    for idx in order:
        det = detections[idx]
        cls_id = int(det.get("cls", -1))
        suppress = False
        for kept_idx in kept:
            kept_det = detections[kept_idx]
            # Merge only close vehicle duplicates. Person is left untouched for visual diagnostics.
            if not (is_vehicle_class(cls_id) and is_vehicle_class(int(kept_det.get("cls", -1)))):
                continue
            dist_m = float(np.linalg.norm(np.array(det["center"], dtype=np.float32) - np.array(kept_det["center"], dtype=np.float32)))
            if dist_m <= PRETRACK_NMS_DISTANCE_M:
                suppress = True
                break
        if not suppress:
            kept.append(idx)
    kept.sort()
    return [detections[i] for i in kept]


def classify_traffic(detections: List[Dict[str, Any]]) -> Dict[str, Dict[str, int | str]]:
    stats: Dict[str, Dict[str, int | str]] = {
        "left": {"vehicle_count": 0, "road_count": 0, "parking_count": 0, "traffic_state": "normal"},
        "right": {"vehicle_count": 0, "road_count": 0, "parking_count": 0, "traffic_state": "normal"},
    }
    for det in detections:
        if not is_vehicle_class(int(det.get("cls", -1))):
            continue
        is_candidate, side = parking_candidate_info(det)
        stats[side]["vehicle_count"] = int(stats[side]["vehicle_count"]) + 1
        if is_candidate:
            stats[side]["parking_count"] = int(stats[side]["parking_count"]) + 1
        else:
            stats[side]["road_count"] = int(stats[side]["road_count"]) + 1

    for side in ("left", "right"):
        if (
            int(stats[side]["vehicle_count"]) >= HEAVY_TRAFFIC_SIDE_TOTAL_THRESHOLD
            and int(stats[side]["road_count"]) >= HEAVY_TRAFFIC_ROAD_THRESHOLD
        ):
            stats[side]["traffic_state"] = "heavy"
    return stats


def draw_traffic_overlay(img: np.ndarray, traffic_stats: Dict[str, Dict[str, int | str]], saved_count: int) -> None:
    h, w = img.shape[:2]
    cv2.rectangle(img, (8, 8), (min(w - 8, 560), 112), (0, 0, 0), -1)
    cv2.putText(img, f"overlay ON | map depth <= {PARKING_MAP_Z_MAX_M:.0f}m | corridor + traffic", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(img, f"saved detections: {saved_count}", (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    y = 80
    for side in ("left", "right"):
        st = traffic_stats[side]
        state = str(st["traffic_state"]).upper()
        color = HEAVY_BGR if state == "HEAVY" else (180, 255, 180)
        text = (
            f"{side.upper()}: {state} | veh={st['vehicle_count']} "
            f"road={st['road_count']} park={st['parking_count']}"
        )
        cv2.putText(img, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
        y += 25

    if str(traffic_stats["left"]["traffic_state"]) == "heavy":
        cv2.putText(img, "HEAVY LEFT", (18, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, HEAVY_BGR, 3)
    if str(traffic_stats["right"]["traffic_state"]) == "heavy":
        cv2.putText(img, "HEAVY RIGHT", (max(18, w - 300), h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, HEAVY_BGR, 3)


def calculate_geo_span_with_current(rows: List[Dict[str, Any]], current_lat: float, current_lon: float) -> float:
    coords = [(float(row["latitude"]), float(row["longitude"])) for row in rows]
    coords.append((float(current_lat), float(current_lon)))
    if len(coords) < 2:
        return 0.0
    max_span = 0.0
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            max_span = max(max_span, calculate_rmse_m(coords[i][0], coords[i][1], coords[j][0], coords[j][1]))
    return float(max_span)


def save_heavy_traffic_events(
    db: JsonDetectionDB,
    telemetry: TelemetryStore,
    frame_id: int,
    traffic_stats: Dict[str, Dict[str, int | str]],
    source_video: str,
) -> None:
    if TRAFFIC_EVENT_SAVE_EVERY_FRAMES <= 0 or frame_id % TRAFFIC_EVENT_SAVE_EVERY_FRAMES != 0:
        return

    frame_msec = telemetry.cam_sync_map.get(frame_id)
    if frame_msec is None:
        return
    gps = telemetry.find_closest_gps(frame_msec)

    for side in ("left", "right"):
        st = traffic_stats[side]
        if st["traffic_state"] != "heavy":
            continue
        db.insert_traffic_event(
            TrafficEvent(
                id=db.next_traffic_id(),
                created_at=datetime.now().isoformat(timespec="seconds"),
                frame_id=int(frame_id),
                latitude=float(gps.lat),
                longitude=float(gps.lon),
                yaw=float(gps.yaw),
                side=side,
                traffic_state="heavy",
                vehicle_count=int(st["vehicle_count"]),
                road_count=int(st["road_count"]),
                parking_count=int(st["parking_count"]),
                source_video=source_video,
            )
        )


def parse_episode_from_video_name(filename: str) -> Optional[str]:
    match = re.search(r"(new\.\d+\.\d+)\.", filename)
    if not match:
        return None
    return match.group(1) + "."


def resolve_start_frame_id(video_name: str, telemetry: TelemetryStore, fallback: int) -> int:
    if FRAME_ID_MODE == "sequential_from_start":
        return fallback
    if FRAME_ID_MODE == "episode_from_filename":
        episode = parse_episode_from_video_name(video_name)
        if episode and episode in telemetry.episode_start_frame:
            return telemetry.episode_start_frame[episode]
        print(f"! Episode for {video_name} was not found in cam.csv, using fallback frame_id={fallback}")
        return fallback
    raise ValueError(f"Unknown FRAME_ID_MODE: {FRAME_ID_MODE}")


def load_camera_matrix(calibration_file: Path) -> np.ndarray:
    """
    Reads a 3x3 camera matrix from OpenCV-style YAML files like farImage.yml / leftDef.yml.
    If the format is not recognized, returns CAMERA_K.
    """
    if not calibration_file.exists():
        print(f"! Calibration file not found: {calibration_file}; using default CAMERA_K")
        return CAMERA_K.copy()

    text = calibration_file.read_text(encoding="utf-8", errors="ignore")

    # OpenCV YAML has tags like !!opencv-matrix and a non-standard %YAML:1.0 header,
    # so normal yaml.safe_load often cannot read it. This regex matches the K matrix block.
    match = re.search(r"K:\s*!!opencv-matrix.*?data:\s*\[(.*?)\]", text, flags=re.DOTALL)
    if match:
        raw_values = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", match.group(1))
        if len(raw_values) >= 9:
            arr = np.array([float(v) for v in raw_values[:9]], dtype=np.float32).reshape(3, 3)
            return arr

    # Fallback for normal YAML/JSON-like configs.
    try:
        import yaml

        cleaned = text.replace("%YAML:1.0", "")
        cleaned = re.sub(r"!!opencv-matrix", "", cleaned)
        data = yaml.safe_load(cleaned)
        if isinstance(data, dict):
            for key in ("K", "camera_matrix", "k_matrix"):
                value = data.get(key)
                if value is None:
                    continue
                if isinstance(value, dict) and "data" in value:
                    arr = np.array(value["data"], dtype=np.float32).reshape(3, 3)
                    return arr
                arr = np.array(value, dtype=np.float32)
                if arr.size == 9:
                    return arr.reshape(3, 3)
    except Exception:
        pass

    print(f"! Could not parse calibration file: {calibration_file}; using default CAMERA_K")
    return CAMERA_K.copy()


def select_device() -> str:
    if DEVICE != "auto":
        return DEVICE
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_predictor(device: str):
    """Loads Cube R-CNN / Omni3D predictor. Heavy imports are intentionally delayed."""
    if not MODEL_WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Model weights not found: {MODEL_WEIGHTS_PATH}")
    if not OMNI3D_REPO_PATH.exists():
        raise FileNotFoundError(f"Omni3D/Cube R-CNN repo not found: {OMNI3D_REPO_PATH}")
    if not OMNI3D_CONFIG_PATH.exists():
        raise FileNotFoundError(f"Cube R-CNN config not found: {OMNI3D_CONFIG_PATH}")

    if str(OMNI3D_REPO_PATH) not in sys.path:
        sys.path.insert(0, str(OMNI3D_REPO_PATH))

    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from cubercnn.config.config import get_cfg_defaults
    import cubercnn.modeling.backbone.resnet  # noqa: F401
    import cubercnn.modeling.backbone.dla  # noqa: F401
    import cubercnn.modeling.meta_arch.rcnn3d  # noqa: F401
    import cubercnn.modeling.roi_heads.cube_head  # noqa: F401

    cfg = get_cfg()
    get_cfg_defaults(cfg)
    cfg.merge_from_file(str(OMNI3D_CONFIG_PATH))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.ROI_CUBE_HEAD.NUM_CLASSES = NUM_CLASSES
    cfg.MODEL.WEIGHTS = str(MODEL_WEIGHTS_PATH)
    cfg.MODEL.DEVICE = device
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = SCORE_THRESH_TEST
    return DefaultPredictor(cfg)


def run_model_on_frame(predictor: Any, frame: np.ndarray, k_matrix: np.ndarray, device: str) -> List[Dict[str, Any]]:
    import torch

    inputs = {
        "image": torch.as_tensor(frame.astype("float32").transpose(2, 0, 1)).to(device),
        "height": INFERENCE_HEIGHT,
        "width": INFERENCE_WIDTH,
        "K": k_matrix,
    }

    with torch.no_grad():
        output = predictor.model([inputs])[0]

    instances = output["instances"].to("cpu")
    detections: List[Dict[str, Any]] = []

    if len(instances) > 0 and instances.has("pred_bbox3D"):
        centers = instances.pred_center_cam.numpy()
        dims = instances.pred_dimensions.numpy()
        yaws = instances.pred_pose.numpy()
        classes = instances.pred_classes.numpy()
        scores = instances.scores.numpy()

        for i in range(len(instances)):
            if float(centers[i][2]) <= MIN_OBJECT_Z_M:
                continue
            refined_cls = refine_class(int(classes[i]), dims[i])
            if refined_cls not in ALLOWED_CLASS_IDS:
                continue
            detections.append(
                {
                    "center": centers[i],
                    "dims": dims[i],
                    "yaw": float(np.array(yaws[i]).flatten()[-1]),
                    "cls": refined_cls,
                    "conf": float(scores[i]),
                }
            )
    return detections


# ======================================================================
#                         PROCESSING LOGIC
# ======================================================================


def save_single_frame_vote(
    db: JsonSingleFrameDB,
    telemetry: TelemetryStore,
    parking_zones: List[Dict[str, Any]],
    zone_ref_lat: float,
    zone_ref_lon: float,
    tram_path: np.ndarray,
    frame_id: int,
    detection_index: int,
    obj: Dict[str, Any],
    source_video: str,
    traffic_stats: Dict[str, Dict[str, int | str]],
) -> Tuple[bool, bool, str]:
    """
    Save one independent per-frame vote.

    Returns:
        processed: candidate was written into JSON (accepted or rejected for diagnostics)
        accepted: candidate is inside an allowed parking GeoJSON zone
        reason: zone/depth/corridor reason
    """
    if not is_vehicle_class(int(obj.get("cls", -1))):
        return False, False, "not_vehicle"

    frame_msec = telemetry.cam_sync_map.get(frame_id)
    if frame_msec is None:
        return False, False, "no_frame_msec"

    trusted_map_candidate, parking_side, in_corridor, depth_filter_reason = parking_map_candidate_info(obj)
    if SINGLE_FRAME_REQUIRE_PARKING_CORRIDOR and not trusted_map_candidate:
        return False, False, depth_filter_reason

    cam_x = float(obj["center"][0])
    cam_z = float(obj["center"][2])
    side = "left" if cam_x < 0 else "right"

    side_traffic_state = str(traffic_stats.get(side, {}).get("traffic_state", "normal"))
    if SINGLE_FRAME_SKIP_HEAVY_TRAFFIC_SIDE and side_traffic_state == "heavy":
        return False, False, "skipped_heavy_traffic_side"

    gps = telemetry.find_closest_gps(frame_msec)

    # Same lateral correction as the tracking-based main_pipeline.py uses before saving map points.
    x_corr = cam_x - LATERAL_OFFSET_METERS if cam_x < 0 else cam_x + LATERAL_OFFSET_METERS
    raw_lat, raw_lon = project_to_world(gps, x_corr, cam_z)

    marker_lat, marker_lon = snap_detection_to_map_marker(tram_path, raw_lat, raw_lon, side)

    check_mode = str(SINGLE_FRAME_ZONE_CHECK_MODE).lower()
    check_candidates: List[Tuple[str, float, float]] = []
    if check_mode == "raw":
        check_candidates.append(("raw", raw_lat, raw_lon))
    elif check_mode == "marker":
        check_candidates.append(("marker", marker_lat, marker_lon))
    else:
        # Default: first check the same point that build_map2 draws, then raw projected point.
        check_candidates.append(("marker", marker_lat, marker_lon))
        check_candidates.append(("raw", raw_lat, raw_lon))

    zone_allowed = False
    zone_reason = "not_checked"
    zone_name = ""
    zone_check_used = check_candidates[0][0]
    zone_check_lat = check_candidates[0][1]
    zone_check_lon = check_candidates[0][2]

    for mode_name, check_lat, check_lon in check_candidates:
        allowed, reason, name = point_in_parking_zones(check_lat, check_lon, side, parking_zones, zone_ref_lat, zone_ref_lon)
        zone_allowed = bool(allowed)
        zone_reason = f"{mode_name}:{reason}"
        zone_name = name or ""
        zone_check_used = mode_name
        zone_check_lat = float(check_lat)
        zone_check_lon = float(check_lon)
        if zone_allowed:
            break

    should_write = bool(zone_allowed or SINGLE_FRAME_SAVE_REJECTED_ZONE_CANDIDATES)
    if not should_write:
        return False, False, zone_reason

    db.insert_vote(
        SingleFrameParkingVote(
            id=db.next_vote_id(),
            created_at=datetime.now().isoformat(timespec="seconds"),
            frame_id=int(frame_id),
            detection_index=int(detection_index),
            class_id=int(obj["cls"]),
            confidence=float(obj["conf"]),
            source_video=source_video,
            side=side,
            cam_x=float(cam_x),
            cam_z=float(cam_z),
            yaw=float(obj["yaw"]),
            latitude=float(raw_lat),
            longitude=float(raw_lon),
            marker_latitude=float(marker_lat),
            marker_longitude=float(marker_lon),
            zone_check_latitude=float(zone_check_lat),
            zone_check_longitude=float(zone_check_lon),
            zone_allowed=bool(zone_allowed),
            zone_name=str(zone_name),
            zone_reason=str(zone_reason),
            zone_check_mode=str(zone_check_used),
            in_parking_corridor=bool(in_corridor),
            trusted_map_candidate=bool(trusted_map_candidate),
            depth_filter_reason=str(depth_filter_reason),
            traffic_state_side=side_traffic_state,
        )
    )
    return True, bool(zone_allowed), str(zone_reason)


def save_final_detection(
    db: JsonDetectionDB,
    telemetry: TelemetryStore,
    frame_id: int,
    object_id: int,
    obj: Dict[str, Any],
    source_video: str,
) -> bool:
    frame_msec = telemetry.cam_sync_map.get(frame_id)
    if frame_msec is None:
        return False

    gps = telemetry.find_closest_gps(frame_msec)

    cam_x = float(obj["center"][0])
    cam_z = float(obj["center"][2])
    trusted_map_candidate, parking_side, in_corridor, depth_filter_reason = parking_map_candidate_info(obj)

    x_corr = cam_x
    side = "left" if x_corr < 0 else "right"
    if x_corr < 0:
        x_corr -= LATERAL_OFFSET_METERS
    else:
        x_corr += LATERAL_OFFSET_METERS

    lat, lon = project_to_world(gps, x_corr, cam_z)

    previous_rows = db.rows_by_object_id(object_id)

    # Do not let far detections poison the stationary test. A parked car can be seen far
    # ahead first, but only observations inside the trusted map-depth window are used to
    # decide whether this object is stationary.
    previous_map_rows = [
        row for row in previous_rows
        if bool(row.get("trusted_map_candidate", row.get("is_parking_candidate", False)))
    ]

    last_seen_for_static = None
    if previous_map_rows:
        last_seen_for_static = max(previous_map_rows, key=lambda row: int(row["frame_id"]))

    current_rmse = 0.0
    if last_seen_for_static is not None:
        current_rmse = calculate_rmse_m(
            lat, lon, float(last_seen_for_static["latitude"]), float(last_seen_for_static["longitude"])
        )

    track_observations = len(previous_rows) + 1
    map_observations = len(previous_map_rows) + 1 if trusted_map_candidate else len(previous_map_rows)
    # For final static validation, use only trusted map-depth rows. Far rows remain in JSON
    # for diagnostics, but they are ignored by the map logic.
    track_span_m = calculate_geo_span_with_current(previous_map_rows, lat, lon) if trusted_map_candidate else 0.0

    # First-level static check: the object must be a vehicle, it must be inside the parking
    # corridor, it must be in the trusted depth range, and its projected GPS trail should not
    # jump around too much.
    is_static = (
        is_vehicle_class(int(obj["cls"]))
        and trusted_map_candidate
        and map_observations >= STATIONARY_MIN_OBSERVATIONS
        and track_span_m <= STATIC_MAX_GEO_SPAN_M
        and current_rmse <= STATIC_MAX_RECENT_RMSE_M
    )

    # Second-level global deduplication: if the same physical parked car was already accepted
    # on the map, do not add a second final parked point. If the current observation is clearly
    # closer to the tram, replace the older farther stationary rows with this closer estimate.
    is_map_duplicate = False
    duplicate_reason = ""
    if is_static:
        near_rows = db.find_near_stationary_parking_rows(lat, lon, side, int(obj["cls"]))
        if near_rows:
            best_existing_z = min(float(row.get("cam_z", 9999.0)) for _, row, _ in near_rows)
            nearest_dist_m = float(near_rows[0][2])

            if cam_z + REPLACE_DUPLICATE_IF_CLOSER_M < best_existing_z:
                indices_to_demote = [idx for idx, _, _ in near_rows]
                db.demote_stationary_rows(
                    indices_to_demote,
                    reason=(
                        f"replaced_by_closer_detection: new_z={cam_z:.1f}m, "
                        f"old_best_z={best_existing_z:.1f}m, dist={nearest_dist_m:.1f}m"
                    ),
                )
                duplicate_reason = (
                    f"closer_detection_replaced_old_cluster: old_best_z={best_existing_z:.1f}m, "
                    f"dist={nearest_dist_m:.1f}m"
                )
            else:
                is_static = False
                is_map_duplicate = True
                duplicate_reason = (
                    f"duplicate_existing_parking_cluster: dist={nearest_dist_m:.1f}m, "
                    f"existing_best_z={best_existing_z:.1f}m, current_z={cam_z:.1f}m"
                )

    db.insert(
        FinalDetection(
            id=db.next_id(),
            created_at=datetime.now().isoformat(timespec="seconds"),
            frame_id=int(frame_id),
            object_id=int(object_id),
            class_id=int(obj["cls"]),
            latitude=float(lat),
            longitude=float(lon),
            cam_x=cam_x,
            cam_z=cam_z,
            yaw=float(obj["yaw"]),
            is_stationary=bool(is_static),
            side=side,
            confidence=float(obj["conf"]),
            rmse=float(current_rmse),
            source_video=source_video,
            # build_map.py uses this field. Now it means: not just inside corridor,
            # but trusted for final map placement by depth as well.
            is_parking_candidate=bool(trusted_map_candidate),
            parking_side=parking_side,
            track_observations=int(track_observations),
            map_observations=int(map_observations),
            track_span_m=float(track_span_m),
            in_parking_corridor=bool(in_corridor),
            trusted_map_candidate=bool(trusted_map_candidate),
            depth_filter_reason=depth_filter_reason,
            is_map_duplicate=bool(is_map_duplicate),
            duplicate_reason=duplicate_reason,
        )
    )
    return True


def calculate_hybrid_metrics(single_db: JsonSingleFrameDB, tracking_db: JsonDetectionDB) -> Dict[str, Any]:
    """Save a compact diagnostic report for the hybrid run."""
    single_rows = single_db.votes
    tracking_rows = tracking_db.detections
    accepted_votes = [r for r in single_rows if bool(r.get("zone_allowed", False))]
    stationary_tracking = [
        r for r in tracking_rows
        if bool(r.get("is_stationary", False))
        and bool(r.get("is_parking_candidate", False))
        and not bool(r.get("is_map_duplicate", False))
        and int(r.get("class_id", -1)) in (0, 1)
    ]
    report = {
        "mode": "hybrid_tracking_and_single_frame_intersection",
        "single_frame_total_votes_saved": len(single_rows),
        "single_frame_accepted_zone_votes": len(accepted_votes),
        "single_frame_rejected_zone_votes": len(single_rows) - len(accepted_votes),
        "tracking_rows_saved": len(tracking_rows),
        "tracking_stationary_candidates": len(stationary_tracking),
        "note": "Final hybrid clusters are produced by build_map3.py as intersection of tracking clusters and single-frame clusters.",
    }
    if accepted_votes:
        conf = [float(r.get("confidence", 0.0)) for r in accepted_votes]
        report["single_frame_avg_confidence_accepted"] = round(float(np.mean(conf)), 4)
        report["single_frame_unique_frames_with_accepted_votes"] = len(set(int(r["frame_id"]) for r in accepted_votes))
    else:
        report["single_frame_avg_confidence_accepted"] = 0.0
        report["single_frame_unique_frames_with_accepted_votes"] = 0

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=4), encoding="utf-8")
    return report


def run_build_map_after_pipeline() -> None:
    """Builds the final Folium map immediately after the detection pipeline finishes."""
    if not BUILD_MAP_AFTER_PIPELINE:
        return

    print("\n=== Building hybrid parking map automatically ===")
    try:
        import build_map3

        build_map3.build_map()
    except Exception as exc:
        print(f"! Could not build hybrid map automatically: {exc}")
        print("! You can still run build_map3.py manually after fixing the map-building issue.")


def process_videos() -> None:
    telemetry = TelemetryStore()
    telemetry.load_all(TELEMETRY_DIR)
    tram_path_for_map = make_tram_path_for_map(telemetry)

    parking_zones_path, parking_zones, _ = load_parking_zones()
    if parking_zones:
        # Use the center of all GeoJSON vertices as a stable local-meters reference.
        all_lats: List[float] = []
        all_lons: List[float] = []
        for zone in parking_zones:
            for polygon in zone["polygons"]:
                for ring in polygon[:1]:
                    for coord in ring:
                        if len(coord) >= 2:
                            all_lons.append(float(coord[0]))
                            all_lats.append(float(coord[1]))
        zone_ref_lat = float(np.mean(all_lats)) if all_lats else float(np.mean(tram_path_for_map[:, 0]))
        zone_ref_lon = float(np.mean(all_lons)) if all_lons else float(np.mean(tram_path_for_map[:, 1]))
    else:
        zone_ref_lat = float(np.mean(tram_path_for_map[:, 0]))
        zone_ref_lon = float(np.mean(tram_path_for_map[:, 1]))
    print(f"Parking zone local reference: lat={zone_ref_lat:.8f}, lon={zone_ref_lon:.8f}")
    if parking_zones_path is not None:
        print(f"Parking zones path: {parking_zones_path}")

    k_matrix = load_camera_matrix(CALIBRATION_FILE)
    print(f"Camera matrix K:\n{k_matrix}")

    single_db = JsonSingleFrameDB(SINGLE_FRAME_JSON_PATH, rewrite_on_start=REWRITE_JSON_DB_ON_START)
    tracking_db = JsonDetectionDB(TRACKING_JSON_DB_PATH, rewrite_on_start=REWRITE_JSON_DB_ON_START)

    device = select_device()
    print(f"Using device: {device}")
    predictor = get_predictor(device)
    tracker = Simple3DTracker(max_distance=TRACKER_MAX_DISTANCE_M)

    video_files = sorted([p for p in VIDEO_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS])
    if not video_files:
        raise FileNotFoundError(f"No video files found in: {VIDEO_DIR}")

    PROCESSED_VIDEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    if PROCESSED_VIDEO_PATH.exists():
        PROCESSED_VIDEO_PATH.unlink()
        print(f"Removed old hybrid processed video: {PROCESSED_VIDEO_PATH}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = None

    sequential_next_frame_id = START_FRAME_ID
    accepted_votes = 0
    processed_single_candidates = 0
    tracking_rows_saved = 0

    for video_path in video_files:
        video_start_frame_id = resolve_start_frame_id(video_path.name, telemetry, sequential_next_frame_id)
        print(f"\n=== Hybrid processing: {video_path.name} | start frame_id={video_start_frame_id} ===")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"! Cannot open video: {video_path}")
            continue

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if MAX_FRAMES_PER_VIDEO is not None:
            frame_count = min(frame_count, MAX_FRAMES_PER_VIDEO) if frame_count else MAX_FRAMES_PER_VIDEO

        local_idx = 0
        pbar = tqdm(total=frame_count if frame_count > 0 else None, desc=video_path.name)

        while cap.isOpened():
            if MAX_FRAMES_PER_VIDEO is not None and local_idx >= MAX_FRAMES_PER_VIDEO:
                break

            ret, frame = cap.read()
            if not ret:
                break

            if out_writer is None:
                h, w = frame.shape[:2]
                out_writer = cv2.VideoWriter(str(PROCESSED_VIDEO_PATH), fourcc, OUTPUT_FPS, (w, h))

            frame_id = video_start_frame_id + local_idx
            draw_frame = frame.copy()
            draw_parking_corridor_overlay(draw_frame, k_matrix)

            detections = run_model_on_frame(predictor, frame, k_matrix, device)
            detections = deduplicate_detections_pretrack(detections)
            traffic_stats = classify_traffic(detections)

            # Method 1: independent single-frame votes validated by GeoJSON zones.
            accepted_detection_indices: set[int] = set()
            for det_index, obj in enumerate(detections):
                processed, accepted, reason = save_single_frame_vote(
                    db=single_db,
                    telemetry=telemetry,
                    parking_zones=parking_zones,
                    zone_ref_lat=zone_ref_lat,
                    zone_ref_lon=zone_ref_lon,
                    tram_path=tram_path_for_map,
                    frame_id=frame_id,
                    detection_index=det_index,
                    obj=obj,
                    source_video=video_path.name,
                    traffic_stats=traffic_stats,
                )
                if processed:
                    processed_single_candidates += 1
                if accepted:
                    accepted_votes += 1
                    accepted_detection_indices.add(det_index)

            # Method 2: tracking-based temporal aggregation.
            tracked_objects = tracker.update(detections)
            for object_id, obj in tracked_objects.items():
                if save_final_detection(tracking_db, telemetry, frame_id, object_id, obj, video_path.name):
                    tracking_rows_saved += 1

                pts_2d = project_to_2d(get_3d_corners(obj["center"], obj["dims"], obj["yaw"]), k_matrix)
                base_label, color = get_detection_draw_style(obj)
                label = f"HYB #{object_id} {base_label}"
                draw_visuals(draw_frame, pts_2d, label, float(obj["center"][2]), color=color)

            save_heavy_traffic_events(tracking_db, telemetry, frame_id, traffic_stats, video_path.name)
            save_heavy_traffic_events(single_db, telemetry, frame_id, traffic_stats, video_path.name)
            draw_traffic_overlay(draw_frame, traffic_stats, tracking_rows_saved)
            cv2.putText(
                draw_frame,
                f"HYBRID: tracking rows={tracking_rows_saved} | SF accepted votes={accepted_votes}",
                (18, min(draw_frame.shape[0] - 12, 138)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )

            out_writer.write(draw_frame)
            if SHOW_WINDOW:
                cv2.imshow("3D Parking Monitoring - hybrid", draw_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            local_idx += 1
            pbar.update(1)

        pbar.close()
        cap.release()
        sequential_next_frame_id = video_start_frame_id + local_idx
        single_db.flush()
        tracking_db.flush()
        print(
            f"Hybrid saved so far: tracking_rows={tracking_rows_saved}; "
            f"single_frame_accepted_votes={accepted_votes}; single_frame_candidates={processed_single_candidates}"
        )

    if out_writer is not None:
        out_writer.release()
    if SHOW_WINDOW:
        cv2.destroyAllWindows()

    single_db.flush()
    tracking_db.flush()
    metrics = calculate_hybrid_metrics(single_db, tracking_db)
    print(f"\nHybrid tracking JSON saved: {TRACKING_JSON_DB_PATH}")
    print(f"Hybrid single-frame JSON saved: {SINGLE_FRAME_JSON_PATH}")
    print(f"Hybrid processed video saved: {PROCESSED_VIDEO_PATH}")
    print(f"Hybrid metrics saved: {METRICS_PATH}")
    print(json.dumps(metrics, ensure_ascii=False, indent=4))

    run_build_map_after_pipeline()


if __name__ == "__main__":
    process_videos()
