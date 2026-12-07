"""Central configuration for the MultiVision Distributed Multi-Camera Video Analysis System."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

BASE_DIR: Path = Path(__file__).resolve().parent

# Ensure Ultralytics writes settings inside the workspace rather than read-only user profiles.
YOLO_CONFIG_DIR: Path = BASE_DIR / ".ultralytics"
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

# Core directories
VIDEOS_DIR: Path = BASE_DIR / "videos"
RESULTS_DIR: Path = BASE_DIR / "results"
DETECTIONS_DIR: Path = RESULTS_DIR / "detections"
ALERTS_DIR: Path = RESULTS_DIR / "alerts"
BENCHMARKS_DIR: Path = RESULTS_DIR / "benchmarks"
MODELS_DIR: Path = BASE_DIR / "models"
OUTPUT_DIR: Path = BASE_DIR / "output"
ANNOTATED_OUTPUT_DIR: Path = OUTPUT_DIR / "annotated"
TESTS_DIR: Path = BASE_DIR / "tests"

ALERT_CONFIG_PATH: Path = RESULTS_DIR / "alert_config.json"
VIDEO_REGISTRY_PATH: Path = RESULTS_DIR / "video_registry.json"

# YOLO11n model & detection settings
MODEL_NAME: str = "yolo11n.pt"
MODEL_PATH: Path = MODELS_DIR / MODEL_NAME
DEFAULT_CONF_THRESHOLD: float = 0.35
DEFAULT_IOU_THRESHOLD: float = 0.45
DEFAULT_IMGSZ: int = 640
DEFAULT_FRAME_STRIDE: int = 1

# COCO class IDs used by MultiVision
TARGET_CLASSES: Dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
PEOPLE_CLASSES = {"person"}
VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}

# Supported video formats
SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v"}
MAX_CONTENT_LENGTH_BYTES: int = 1024 * 1024 * 1024  # 1 GB per upload

# Flask client-server defaults
FLASK_HOST: str = os.environ.get("MULTIVISION_SERVER_HOST", "0.0.0.0")
FLASK_PORT: int = int(os.environ.get("MULTIVISION_SERVER_PORT", "5000"))
CLIENT_SERVER_IP: str = os.environ.get("MULTIVISION_CLIENT_HOST", "127.0.0.1")
CLIENT_SERVER_PORT: int = int(os.environ.get("MULTIVISION_CLIENT_PORT", str(FLASK_PORT)))

# Parallel processing defaults
LOGICAL_CPU_COUNT: int = os.cpu_count() or 4
DEFAULT_WORKER_COUNT: int = min(4, LOGICAL_CPU_COUNT)
DEFAULT_DEVICE_STRATEGY: str = "auto"  # "auto" | "cpu" | "cuda"


@dataclass(frozen=True)
class CameraConfig:
    """Configuration metadata for one surveillance camera source."""

    camera_id: str
    folder_name: str
    display_name: str
    short_name: str
    location: str
    default_crowd_threshold: int


CAMERAS: Dict[str, CameraConfig] = {
    "Camera_1": CameraConfig(
        camera_id="Camera_1",
        folder_name="camera_1",
        display_name="Camera 1 – College Entrance",
        short_name="Entrance",
        location="College Entrance",
        default_crowd_threshold=5,
    ),
    "Camera_2": CameraConfig(
        camera_id="Camera_2",
        folder_name="camera_2",
        display_name="Camera 2 – College Corridor",
        short_name="Corridor",
        location="College Corridor",
        default_crowd_threshold=6,
    ),
    "Camera_3": CameraConfig(
        camera_id="Camera_3",
        folder_name="camera_3",
        display_name="Camera 3 – Parking Area",
        short_name="Parking",
        location="Parking Area",
        default_crowd_threshold=4,
    ),
    "Camera_4": CameraConfig(
        camera_id="Camera_4",
        folder_name="camera_4",
        display_name="Camera 4 – Library",
        short_name="Library",
        location="Library",
        default_crowd_threshold=8,
    ),
}

CAMERA_IDS: List[str] = list(CAMERAS.keys())

CAMERA_ALIASES: Dict[str, str] = {}
for _cid, _cfg in CAMERAS.items():
    CAMERA_ALIASES[_cid.lower()] = _cid
    CAMERA_ALIASES[_cfg.folder_name.lower()] = _cid
    CAMERA_ALIASES[_cfg.short_name.lower()] = _cid
    CAMERA_ALIASES[_cid.replace("_", "").lower()] = _cid


def normalize_camera_id(camera_id: str) -> str:
    """Normalize camera identifier variants (e.g. 'camera_1', 'Camera_1') to canonical ID."""
    if not isinstance(camera_id, str):
        raise ValueError(f"Invalid camera_id type: {type(camera_id).__name__}")
    key = camera_id.strip().lower()
    if key in CAMERA_ALIASES:
        return CAMERA_ALIASES[key]
    raise ValueError(f"Unknown camera_id '{camera_id}'. Expected one of {CAMERA_IDS}.")


def get_camera_video_dir(camera_id: str) -> Path:
    """Return the storage directory for a given camera ID."""
    canonical = normalize_camera_id(camera_id)
    return VIDEOS_DIR / CAMERAS[canonical].folder_name


def ensure_project_directories() -> None:
    """Create all required MultiVision directories if they do not exist."""
    dirs = [
        YOLO_CONFIG_DIR,
        VIDEOS_DIR,
        RESULTS_DIR,
        DETECTIONS_DIR,
        ALERTS_DIR,
        BENCHMARKS_DIR,
        MODELS_DIR,
        OUTPUT_DIR,
        ANNOTATED_OUTPUT_DIR,
        TESTS_DIR,
        *(VIDEOS_DIR / cam.folder_name for cam in CAMERAS.values()),
    ]
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


ensure_project_directories()
