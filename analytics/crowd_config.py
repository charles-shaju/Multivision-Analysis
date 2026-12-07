"""Persistence helpers for per-camera crowd alert thresholds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import config


def load_crowd_config(
    config_path: str | Path = config.ALERT_CONFIG_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Load crowd thresholds, using camera defaults for missing or invalid data."""
    defaults = {
        cid: {"crowd_threshold": camera.default_crowd_threshold}
        for cid, camera in config.CAMERAS.items()
    }

    path = Path(config_path)
    if not path.exists():
        return defaults

    try:
        with path.open("r", encoding="utf-8") as f:
            saved = json.load(f)
        if not isinstance(saved, dict):
            return defaults
        for cid, camera_config in saved.items():
            if cid in defaults and isinstance(camera_config, dict):
                defaults[cid]["crowd_threshold"] = camera_config.get(
                    "crowd_threshold",
                    defaults[cid]["crowd_threshold"],
                )
    except (json.JSONDecodeError, OSError):
        pass
    return defaults


def save_crowd_config(
    crowd_config: Dict[str, Dict[str, Any]],
    config_path: str | Path = config.ALERT_CONFIG_PATH,
) -> Path:
    """Persist only crowd thresholds, omitting obsolete alert settings."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        cid: {"crowd_threshold": int(camera_config["crowd_threshold"])}
        for cid, camera_config in crowd_config.items()
        if cid in config.CAMERAS and "crowd_threshold" in camera_config
    }
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)
    return path
