"""Tests for RTSP camera capture and live inference workers."""

from __future__ import annotations

import time
from types import SimpleNamespace

import cv2
import numpy as np

from source import live_stream


def test_live_manager_processes_multiple_camera_streams(monkeypatch) -> None:
    frame = np.zeros((120, 100, 3), dtype=np.uint8)

    class FakeCapture:
        def __init__(self, *_args) -> None:
            self.closed = False

        def set(self, *_args) -> bool:
            return True

        def isOpened(self) -> bool:
            return not self.closed

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep(0.01)
            return (not self.closed, frame.copy() if not self.closed else None)

        def release(self) -> None:
            self.closed = True

    class FakeModel:
        def predict(self, **_kwargs) -> list[SimpleNamespace]:
            return [SimpleNamespace(boxes=None)]

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(
        live_stream,
        "get_yolo_model",
        lambda **_kwargs: (FakeModel(), "cpu"),
    )

    streams = {
        f"Camera_{index}": f"rtsp://test/camera{index}"
        for index in range(1, 5)
    }
    manager = live_stream.LiveStreamManager(streams)
    manager.start()
    try:
        deadline = time.monotonic() + 3
        snapshots = manager.snapshots()
        while (
            any(snapshot["frame"] is None for snapshot in snapshots.values())
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
            snapshots = manager.snapshots()

        assert list(snapshots) == list(streams)
        for snapshot in snapshots.values():
            assert snapshot["status"] == "Connected"
            assert snapshot["frame"] is not None
            assert snapshot["people_count"] == 0
            assert snapshot["vehicle_count"] == 0
    finally:
        manager.stop()
