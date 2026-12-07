"""Module 5 (Part 1): Crowd Density Monitoring & Alert History Management."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from analytics.crowd_config import load_crowd_config

ALERTS_HISTORY_FILE = "alerts_history.json"


def _alerts_path(alerts_dir: str | Path = config.ALERTS_DIR) -> Path:
    return Path(alerts_dir) / ALERTS_HISTORY_FILE


def load_alert_history(alerts_dir: str | Path = config.ALERTS_DIR) -> List[Dict[str, Any]]:
    """Load persisted alert history records (newest first)."""
    path = _alerts_path(alerts_dir)
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            if not isinstance(data, list):
                return []
            return [
                alert
                for alert in data
                if isinstance(alert, dict)
                and alert.get("alert_type") == "HIGH CROWD DENSITY ALERT"
            ]
    except (json.JSONDecodeError, OSError):
        return []


def save_alert_history(
    alerts: List[Dict[str, Any]],
    alerts_dir: str | Path = config.ALERTS_DIR,
) -> Path:
    """Persist alert history list atomically."""
    path = _alerts_path(alerts_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(alerts, f, indent=2)
    tmp.replace(path)
    return path


def clear_alert_history(alerts_dir: str | Path = config.ALERTS_DIR) -> None:
    """Clear stored alert history."""
    save_alert_history([], alerts_dir=alerts_dir)


def check_crowd_density(
    detection_result: Dict[str, Any],
    threshold: Optional[int] = None,
    config_path: str | Path = config.ALERT_CONFIG_PATH,
) -> List[Dict[str, Any]]:
    """Evaluate a camera's detection result against its maximum crowd threshold."""
    cam_id = config.normalize_camera_id(detection_result["camera_id"])
    if threshold is None:
        cfg = load_crowd_config(config_path=config_path).get(cam_id, {})
        threshold = int(
            cfg.get("crowd_threshold", config.CAMERAS[cam_id].default_crowd_threshold)
        )

    peak_people = int(detection_result.get("people_count", 0))
    if peak_people <= threshold:
        return []

    # Find the exact frame where peak crowd occurred for timestamp accuracy.
    peak_frame_ts = 0.0
    peak_frame_idx = 0
    for f_entry in detection_result.get("frame_detections", []):
        if int(f_entry.get("people_in_frame", 0)) == peak_people:
            peak_frame_ts = float(f_entry.get("timestamp_sec", 0.0))
            peak_frame_idx = int(f_entry.get("frame_index", 0))
            break

    severity = "CRITICAL" if peak_people >= threshold * 2 else "HIGH"
    return [
        {
            "camera_id": cam_id,
            "display_name": config.CAMERAS[cam_id].display_name,
            "alert_type": "HIGH CROWD DENSITY ALERT",
            "severity": severity,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "video_timestamp_sec": peak_frame_ts,
            "frame_index": peak_frame_idx,
            "people_count": peak_people,
            "threshold": threshold,
            "message": (
                f"{cam_id}: HIGH CROWD DENSITY ALERT — {peak_people} people detected "
                f"(threshold: {threshold}) at t={peak_frame_ts:.2f}s."
            ),
        }
    ]


def evaluate_camera_alerts(
    detection_result: Dict[str, Any],
    config_path: str | Path = config.ALERT_CONFIG_PATH,
) -> List[Dict[str, Any]]:
    """Evaluate crowd density for one camera."""
    if detection_result.get("status") != "Completed":
        return []
    return check_crowd_density(detection_result, config_path=config_path)


def evaluate_all_and_record(
    detection_results: Dict[str, Dict[str, Any]],
    alerts_dir: str | Path = config.ALERTS_DIR,
    config_path: str | Path = config.ALERT_CONFIG_PATH,
    append_history: bool = True,
) -> List[Dict[str, Any]]:
    """Evaluate alerts for all camera results and persist to alert history."""
    new_alerts: List[Dict[str, Any]] = []
    for cid in config.CAMERA_IDS:
        if cid in detection_results:
            new_alerts.extend(
                evaluate_camera_alerts(detection_results[cid], config_path=config_path)
            )

    if new_alerts:
        history = load_alert_history(alerts_dir=alerts_dir) if append_history else []
        combined = new_alerts + history
        save_alert_history(combined[:500], alerts_dir=alerts_dir)
    elif not append_history:
        save_alert_history([], alerts_dir=alerts_dir)

    return new_alerts
