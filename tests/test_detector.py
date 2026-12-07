"""Tests for Module 3: YOLO11n Object Detection."""

from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from detection import detector


def _make_sample_video(path: Path, frames: int = 6, width: int = 320, height: int = 240) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        cv2.putText(frame, f"Frame {i}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
        writer.write(frame)
    writer.release()
    return path


def test_model_loads_with_expected_classes() -> None:
    assert config.MODEL_PATH.exists(), f"Missing YOLO11n weights at {config.MODEL_PATH}"
    model, device = detector.get_yolo_model()
    assert device in {"cpu", "cuda:0"}
    for cls_id, cls_name in config.TARGET_CLASSES.items():
        assert model.names[cls_id] == cls_name


def test_detect_live_frame_returns_counts_and_annotated_frame() -> None:
    class FakeTensor:
        def __init__(self, values: list[list[float]] | list[float]) -> None:
            self.values = np.array(values)

        def cpu(self) -> "FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self.values

    class FakeModel:
        def predict(self, **_kwargs: object) -> list[SimpleNamespace]:
            boxes = SimpleNamespace(
                xyxy=FakeTensor([[20, 40, 60, 90]]),
                cls=FakeTensor([0]),
                conf=FakeTensor([0.9]),
            )
            return [SimpleNamespace(boxes=boxes)]

    frame = np.zeros((120, 100, 3), dtype=np.uint8)
    result = detector.detect_live_frame(
        frame=frame,
        camera_id="Camera_1",
        model=FakeModel(),
    )

    assert result["camera_id"] == "Camera_1"
    assert result["people_count"] == 1
    assert result["vehicle_count"] == 0
    assert result["detections"][0]["class_name"] == "person"
    assert tuple(result["frame"][40, 20]) == (80, 220, 120)


def test_process_video_returns_structured_output(tmp_path: Path) -> None:
    video_path = _make_sample_video(tmp_path / "cam1.mp4", frames=6)
    out_dir = tmp_path / "annotated"
    res_dir = tmp_path / "detections"

    res = detector.process_video(
        video_path=video_path,
        camera_id="Camera_1",
        frame_stride=2,
        save_annotated=True,
        output_dir=out_dir,
        save_results=True,
        results_dir=res_dir,
    )

    # Required structured keys
    for key in ("camera_id", "people_count", "vehicle_count", "processing_time", "fps"):
        assert key in res

    assert res["camera_id"] == "Camera_1"
    assert res["frames_total"] == 6
    assert res["frames_processed"] == 3
    assert res["processing_time"] > 0
    assert res["fps"] > 0
    assert res["status"] == "Completed"
    assert Path(res["annotated_video_path"]).exists()
    assert Path(res["preview_image_path"]).exists()

    loaded = detector.load_latest_detection("Camera_1", results_dir=res_dir)
    assert loaded is not None
    assert loaded["camera_id"] == "Camera_1"
    assert loaded["frames_processed"] == 3


def test_process_video_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        detector.process_video(tmp_path / "missing.mp4", "Camera_1", save_results=False)
