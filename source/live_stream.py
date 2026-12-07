"""Concurrent RTSP capture and live YOLO inference for configured cameras."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np

import config
from detection.detector import detect_live_frame, get_yolo_model

_MODEL_LOAD_LOCK = threading.Lock()


class LiveCameraWorker:
    """Capture and infer one RTSP camera feed using independent threads."""

    def __init__(
        self,
        camera_id: str,
        stream_url: str,
        model_path: str | Path = config.MODEL_PATH,
        conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = config.DEFAULT_IOU_THRESHOLD,
        imgsz: int = config.DEFAULT_IMGSZ,
        frame_stride: int = 1,
        device_strategy: str = config.DEFAULT_DEVICE_STRATEGY,
    ) -> None:
        self.camera_id = config.normalize_camera_id(camera_id)
        self.stream_url = stream_url.strip()
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.frame_stride = max(1, int(frame_stride))
        self.device_strategy = device_strategy

        self._stop_event = threading.Event()
        self._condition = threading.Condition()
        self._capture: Optional[cv2.VideoCapture] = None
        self._capture_thread: Optional[threading.Thread] = None
        self._inference_thread: Optional[threading.Thread] = None
        self._raw_frame: Optional[np.ndarray] = None
        self._raw_frame_id = 0
        self._last_inferred_frame_id = 0
        self._annotated_frame: Optional[np.ndarray] = None
        self._people_count = 0
        self._vehicle_count = 0
        self._inference_fps = 0.0
        self._connection_status = "Stopped"
        self._connection_error: Optional[str] = None
        self._inference_error: Optional[str] = None
        self._last_frame_time: Optional[float] = None

    def start(self) -> None:
        """Start capture and inference threads for this camera."""
        if self._capture_thread and self._capture_thread.is_alive():
            return

        self._stop_event.clear()
        with self._condition:
            self._connection_status = "Connecting"
            self._connection_error = None
            self._inference_error = None

        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name=f"{self.camera_id}-capture",
            daemon=True,
        )
        self._inference_thread = threading.Thread(
            target=self._inference_loop,
            name=f"{self.camera_id}-inference",
            daemon=True,
        )
        self._capture_thread.start()
        self._inference_thread.start()

    def stop(self) -> None:
        """Stop the worker and release its RTSP capture."""
        self._stop_event.set()
        with self._condition:
            capture = self._capture
            self._condition.notify_all()
        if capture is not None:
            capture.release()

        for thread in (self._capture_thread, self._inference_thread):
            if thread is not None:
                thread.join(timeout=3.0)

        with self._condition:
            self._capture = None
            self._connection_status = "Stopped"
            self._condition.notify_all()

    def snapshot(self) -> Dict[str, Any]:
        """Return the latest annotated frame and its status for the dashboard."""
        with self._condition:
            frame = self._annotated_frame.copy() if self._annotated_frame is not None else None
            error = self._inference_error or self._connection_error
            status = "Error" if self._inference_error else self._connection_status
            return {
                "camera_id": self.camera_id,
                "status": status,
                "error": error,
                "frame": frame,
                "people_count": self._people_count,
                "vehicle_count": self._vehicle_count,
                "inference_fps": self._inference_fps,
                "last_frame_time": self._last_frame_time,
            }

    def _capture_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                capture = cv2.VideoCapture(self.stream_url, cv2.CAP_FFMPEG)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except cv2.error as exc:
                with self._condition:
                    self._connection_status = "Reconnecting"
                    self._connection_error = f"OpenCV failed to open the RTSP stream: {exc}"
                self._stop_event.wait(2.0)
                continue

            with self._condition:
                self._capture = capture

            if not capture.isOpened():
                with self._condition:
                    self._connection_status = "Reconnecting"
                    self._connection_error = "Could not open RTSP stream."
                capture.release()
                self._stop_event.wait(2.0)
                continue

            with self._condition:
                self._connection_status = "Connected"
                self._connection_error = None

            while not self._stop_event.is_set():
                try:
                    ok, frame = capture.read()
                except cv2.error as exc:
                    with self._condition:
                        self._connection_status = "Reconnecting"
                        self._connection_error = f"OpenCV failed while reading the stream: {exc}"
                    break
                if not ok or frame is None:
                    with self._condition:
                        self._connection_status = "Reconnecting"
                        self._connection_error = "RTSP stream stopped sending frames."
                    break

                with self._condition:
                    self._raw_frame = frame
                    self._raw_frame_id += 1
                    self._last_frame_time = time.time()
                    self._condition.notify_all()

            capture.release()
            with self._condition:
                if self._capture is capture:
                    self._capture = None
            self._stop_event.wait(1.0)

    def _inference_loop(self) -> None:
        try:
            with _MODEL_LOAD_LOCK:
                model, device = get_yolo_model(
                    model_path=self.model_path,
                    device=self.device_strategy,
                    use_cache=False,
                )
            while not self._stop_event.is_set():
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._stop_event.is_set()
                        or self._raw_frame_id > self._last_inferred_frame_id,
                        timeout=0.5,
                    )
                    if self._stop_event.is_set():
                        return
                    if self._raw_frame is None:
                        continue
                    frame = self._raw_frame.copy()
                    frame_id = self._raw_frame_id
                    self._last_inferred_frame_id = frame_id

                if frame_id % self.frame_stride:
                    continue

                inference_start = time.perf_counter()
                result = detect_live_frame(
                    frame=frame,
                    camera_id=self.camera_id,
                    model=model,
                    conf_threshold=self.conf_threshold,
                    iou_threshold=self.iou_threshold,
                    imgsz=self.imgsz,
                    device=device,
                )
                inference_time = max(time.perf_counter() - inference_start, 1e-6)

                with self._condition:
                    self._annotated_frame = result["frame"]
                    self._people_count = result["people_count"]
                    self._vehicle_count = result["vehicle_count"]
                    self._inference_fps = round(1.0 / inference_time, 2)
                    self._inference_error = None
        except Exception as exc:
            with self._condition:
                self._inference_error = f"{type(exc).__name__}: {exc}"


class LiveStreamManager:
    """Manage independent live workers for one or more camera RTSP streams."""

    def __init__(
        self,
        streams: Dict[str, str],
        model_path: str | Path = config.MODEL_PATH,
        conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = config.DEFAULT_IOU_THRESHOLD,
        imgsz: int = config.DEFAULT_IMGSZ,
        frame_stride: int = 1,
        device_strategy: str = config.DEFAULT_DEVICE_STRATEGY,
    ) -> None:
        self.workers = {
            config.normalize_camera_id(camera_id): LiveCameraWorker(
                camera_id=camera_id,
                stream_url=stream_url,
                model_path=model_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                imgsz=imgsz,
                frame_stride=frame_stride,
                device_strategy=device_strategy,
            )
            for camera_id, stream_url in streams.items()
            if stream_url.strip()
        }

    def start(self) -> None:
        """Start all configured camera workers."""
        if not self.workers:
            raise ValueError("Provide at least one RTSP stream URL.")
        for worker in self.workers.values():
            worker.start()

    def stop(self) -> None:
        """Stop every camera worker."""
        for worker in self.workers.values():
            worker.stop()

    def snapshots(self) -> Dict[str, Dict[str, Any]]:
        """Collect the latest state of every configured camera."""
        return {camera_id: worker.snapshot() for camera_id, worker in self.workers.items()}
