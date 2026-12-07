"""Tests for Module 5: Crowd Monitoring, Restricted-Zone Intrusion, and Tabular Utils."""

from __future__ import annotations

from pathlib import Path

import config
from analytics.crowd_monitor import (
    check_crowd_density,
    evaluate_all_and_record,
    load_alert_history,
)
from analytics.crowd_config import load_crowd_config, save_crowd_config
from analytics.tabular import to_display_table, write_rows_to_csv


def test_crowd_density_alert_triggered_above_threshold(tmp_path: Path) -> None:
    cfg_path = tmp_path / "alert_config.json"
    save_crowd_config({"Camera_1": {"crowd_threshold": 3}}, config_path=cfg_path)

    det_ok = {
        "camera_id": "Camera_1",
        "status": "Completed",
        "people_count": 3,
        "frame_detections": [{"frame_index": 0, "timestamp_sec": 0.0, "people_in_frame": 3, "boxes": []}],
    }
    assert check_crowd_density(det_ok, config_path=cfg_path) == []

    det_high = {
        "camera_id": "Camera_1",
        "status": "Completed",
        "people_count": 5,
        "frame_detections": [{"frame_index": 4, "timestamp_sec": 0.4, "people_in_frame": 5, "boxes": []}],
    }
    alerts = check_crowd_density(det_high, config_path=cfg_path)
    assert len(alerts) == 1
    assert alerts[0]["alert_type"] == "HIGH CROWD DENSITY ALERT"
    assert alerts[0]["camera_id"] == "Camera_1"
    assert alerts[0]["people_count"] == 5
    assert alerts[0]["video_timestamp_sec"] == 0.4


def test_crowd_alerts_and_history_persistence(tmp_path: Path) -> None:
    cfg_path = tmp_path / "alert_config.json"
    alerts_dir = tmp_path / "alerts"
    save_crowd_config(
        {"Camera_3": {"crowd_threshold": 2, "restricted_zone": [[0, 0], [1, 1]]}},
        config_path=cfg_path,
    )
    assert load_crowd_config(config_path=cfg_path)["Camera_3"] == {"crowd_threshold": 2}
    assert "restricted_zone" not in cfg_path.read_text(encoding="utf-8")

    det_res = {
        "camera_id": "Camera_3",
        "status": "Completed",
        "people_count": 4,
        "frame_detections": [
            {
                "frame_index": 2,
                "timestamp_sec": 0.2,
                "people_in_frame": 4,
                "boxes": [],
            }
        ],
    }

    recorded = evaluate_all_and_record({"Camera_3": det_res}, alerts_dir=alerts_dir, config_path=cfg_path)
    assert len(recorded) == 1
    assert recorded[0]["alert_type"] == "HIGH CROWD DENSITY ALERT"
    history = load_alert_history(alerts_dir=alerts_dir)
    assert len(history) == 1


def test_alert_history_ignores_legacy_intrusion_records(tmp_path: Path) -> None:
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    (alerts_dir / "alerts_history.json").write_text(
        '[{"alert_type":"RESTRICTED ZONE INTRUSION ALERT"},'
        '{"alert_type":"HIGH CROWD DENSITY ALERT"}]',
        encoding="utf-8",
    )

    history = load_alert_history(alerts_dir=alerts_dir)
    assert [alert["alert_type"] for alert in history] == ["HIGH CROWD DENSITY ALERT"]


def test_tabular_fallback_display_and_csv(tmp_path: Path) -> None:
    rows = [{"camera_id": "Camera_1", "people_count": 4, "fps": 12.5}]
    table = to_display_table(rows)
    assert table is not None
    csv_path = write_rows_to_csv(rows, tmp_path / "out.csv")
    assert csv_path.exists()
    content = csv_path.read_text(encoding="utf-8")
    assert "Camera_1" in content
