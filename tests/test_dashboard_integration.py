"""Integration tests for the Streamlit dashboard and full end-to-end pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

import config


def _make_clip(path: Path, frames: int = 4) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((240, 320, 3), 60 + i * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


def test_streamlit_all_pages_render_without_error() -> None:
    app_path = str(config.BASE_DIR / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception, f"Overview page raised exception: {at.exception}"

    page_names = [
        "Overview Dashboard",
        "Camera Monitoring",
        "Live Cameras",
        "Alerts & Notifications",
        "Performance Analysis",
        "System Information",
    ]
    for name in page_names:
        at.sidebar.radio[0].set_value(name).run()
        assert not at.exception, f"Page '{name}' raised exception: {at.exception}"
