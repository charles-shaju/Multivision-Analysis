"""Module 3: YOLO11n Object Detection Engine for MultiVision.

Uses Ultralytics YOLO11n and OpenCV to detect people and vehicles across video
frames, render annotated outputs, compute per-frame and peak detection metrics,
and persist structured JSON detection results.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

import config

# Ensure Ultralytics settings stay inside workspace before importing YOLO.
os.environ.setdefault("YOLO_CONFIG_DIR", str(config.YOLO_CONFIG_DIR))
from ultralytics import YOLO  # noqa: E402

# Process-local cache so each worker process loads the YOLO11n weights once.
_MODEL_CACHE: Dict[Tuple[str, str], YOLO] = {}

_CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (80, 220, 120),      # Green (BGR)
    "car": (255, 190, 50),         # Cyan-blue
    "motorcycle": (255, 140, 200), # Lavender
    "bus": (0, 175, 255),          # Amber
    "truck": (60, 110, 255),       # Orange-red
}


def resolve_device(strategy: str = config.DEFAULT_DEVICE_STRATEGY) -> str:
    """Resolve execution device ('cpu' or 'cuda:0') from strategy and hardware."""
    norm = (strategy or "auto").strip().lower()
    if norm == "cpu":
        return "cpu"
    if norm in {"cuda", "gpu", "cuda:0"}:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def get_yolo_model(
    model_path: str | Path = config.MODEL_PATH,
    device: Optional[str] = None,
    use_cache: bool = True,
) -> Tuple[YOLO, str]:
    """Load the YOLO11n model (cached per process + device when use_cache=True)."""
    resolved_device = resolve_device(device or config.DEFAULT_DEVICE_STRATEGY)
    path_str = str(Path(model_path))
    cache_key = (path_str, resolved_device)

    if use_cache and cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key], resolved_device

    model = YOLO(path_str)
    if use_cache:
        _MODEL_CACHE[cache_key] = model
    return model, resolved_device


def clear_model_cache() -> None:
    """Clear the process-local YOLO model cache."""
    _MODEL_CACHE.clear()


def draw_detections(
    frame: np.ndarray,
    detections: List[Dict[str, Any]],
    camera_id: str,
    people_in_frame: int,
    vehicles_in_frame: int,
) -> np.ndarray:
    """Draw bounding boxes, class labels, confidence scores, and HUD on a frame."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox_xyxy"]]
        cls_name = det["class_name"]
        conf = det["confidence"]
        color = _CLASS_COLORS.get(cls_name, (200, 200, 200))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top_y = max(y1, th + baseline + 4)
        cv2.rectangle(
            annotated,
            (x1, top_y - th - baseline - 4),
            (x1 + tw + 6, top_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, top_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (15, 15, 20),
            1,
            cv2.LINE_AA,
        )

    # Top surveillance HUD bar
    cv2.rectangle(annotated, (0, 0), (width, 32), (18, 22, 30), -1)
    hud_text = (
        f"{camera_id} | People: {people_in_frame} | Vehicles: {vehicles_in_frame}"
    )
    cv2.putText(
        annotated,
        hud_text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (235, 242, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


def detect_live_frame(
    frame: np.ndarray,
    camera_id: str,
    model: YOLO,
    conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = config.DEFAULT_IOU_THRESHOLD,
    imgsz: int = config.DEFAULT_IMGSZ,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Run one YOLO inference and annotate a live camera frame."""
    canonical_cam = config.normalize_camera_id(camera_id)
    height, width = frame.shape[:2]
    results = model.predict(
        source=frame,
        classes=sorted(config.TARGET_CLASSES),
        conf=conf_threshold,
        iou=iou_threshold,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )

    detections: List[Dict[str, Any]] = []
    people_count = 0
    vehicle_count = 0

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        xyxy_arr = boxes.xyxy.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy().astype(int)
        conf_arr = boxes.conf.cpu().numpy()

        for xyxy, cls_id, confidence in zip(xyxy_arr, cls_arr, conf_arr):
            class_name = config.TARGET_CLASSES.get(int(cls_id))
            if class_name is None:
                continue
            bbox = [float(value) for value in xyxy]
            detections.append(
                {
                    "class_name": class_name,
                    "confidence": round(float(confidence), 4),
                    "bbox_xyxy": bbox,
                }
            )
            if class_name in config.PEOPLE_CLASSES:
                people_count += 1
            elif class_name in config.VEHICLE_CLASSES:
                vehicle_count += 1

    annotated_frame = draw_detections(
        frame=frame,
        detections=detections,
        camera_id=canonical_cam,
        people_in_frame=people_count,
        vehicles_in_frame=vehicle_count,
    )
    return {
        "camera_id": canonical_cam,
        "frame": annotated_frame,
        "people_count": people_count,
        "vehicle_count": vehicle_count,
        "frame_width": width,
        "frame_height": height,
        "detections": detections,
    }


def process_video(
    video_path: str | Path,
    camera_id: str,
    model_path: str | Path = config.MODEL_PATH,
    conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = config.DEFAULT_IOU_THRESHOLD,
    imgsz: int = config.DEFAULT_IMGSZ,
    frame_stride: int = config.DEFAULT_FRAME_STRIDE,
    save_annotated: bool = True,
    output_dir: str | Path = config.ANNOTATED_OUTPUT_DIR,
    save_results: bool = True,
    results_dir: str | Path = config.DETECTIONS_DIR,
    device: Optional[str] = None,
    use_model_cache: bool = True,
) -> Dict[str, Any]:
    """Run YOLO11n detection on a video file and return structured metrics.

    Counts distinguish simultaneous per-frame peaks (`people_count`,
    `vehicle_count`) from cumulative per-frame detections
    (`total_people_detections`, `total_vehicle_detections`).
    """
    canonical_cam = config.normalize_camera_id(camera_id)
    src_path = Path(video_path)
    if not src_path.exists() or not src_path.is_file():
        raise FileNotFoundError(f"Video not found for {canonical_cam}: {src_path}")

    stride = max(1, int(frame_stride))
    model, resolved_device = get_yolo_model(
        model_path=model_path,
        device=device,
        use_cache=use_model_cache,
    )

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV failed to open video: {src_path}")

    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if video_fps <= 0:
        video_fps = 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames_header = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    writer: Optional[cv2.VideoWriter] = None
    annotated_video_path: Optional[str] = None
    preview_image_path: Optional[str] = None
    out_dir_path = Path(output_dir)

    if save_annotated and width > 0 and height > 0:
        out_dir_path.mkdir(parents=True, exist_ok=True)
        out_file = out_dir_path / f"{canonical_cam}_annotated.mp4"
        write_fps = max(1.0, video_fps / stride)
        writer = cv2.VideoWriter(
            str(out_file),
            cv2.VideoWriter_fourcc(*"mp4v"),
            write_fps,
            (width, height),
        )
        if writer.isOpened():
            annotated_video_path = str(out_file.resolve())
        else:
            writer.release()
            writer = None

    target_class_ids = sorted(config.TARGET_CLASSES.keys())
    class_breakdown: Dict[str, int] = {name: 0 for name in config.TARGET_CLASSES.values()}
    frame_detections: List[Dict[str, Any]] = []

    frames_read = 0
    frames_processed = 0
    total_people_detections = 0
    total_vehicle_detections = 0
    peak_people_per_frame = 0
    peak_vehicles_per_frame = 0

    best_preview_frame: Optional[np.ndarray] = None
    best_preview_score = -1

    start_time = time.perf_counter()
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx = frames_read
            frames_read += 1
            if frame_idx % stride != 0:
                continue

            if width <= 0 or height <= 0:
                height, width = frame.shape[:2]

            results = model.predict(
                source=frame,
                classes=target_class_ids,
                conf=conf_threshold,
                iou=iou_threshold,
                imgsz=imgsz,
                device=resolved_device,
                verbose=False,
            )

            boxes_in_frame: List[Dict[str, Any]] = []
            people_in_frame = 0
            vehicles_in_frame = 0

            if results and results[0].boxes is not None:
                boxes_obj = results[0].boxes
                xyxy_arr = boxes_obj.xyxy.cpu().numpy()
                cls_arr = boxes_obj.cls.cpu().numpy().astype(int)
                conf_arr = boxes_obj.conf.cpu().numpy()

                for xyxy, cls_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
                    cls_name = config.TARGET_CLASSES.get(int(cls_id))
                    if cls_name is None:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in xyxy]
                    conf_f = round(float(conf), 4)
                    class_breakdown[cls_name] += 1

                    if cls_name in config.PEOPLE_CLASSES:
                        people_in_frame += 1
                    elif cls_name in config.VEHICLE_CLASSES:
                        vehicles_in_frame += 1

                    boxes_in_frame.append(
                        {
                            "class_name": cls_name,
                            "confidence": conf_f,
                            "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                            "bbox_norm": [
                                round(x1 / max(width, 1), 4),
                                round(y1 / max(height, 1), 4),
                                round(x2 / max(width, 1), 4),
                                round(y2 / max(height, 1), 4),
                            ],
                        }
                    )

            frames_processed += 1
            total_people_detections += people_in_frame
            total_vehicle_detections += vehicles_in_frame
            peak_people_per_frame = max(peak_people_per_frame, people_in_frame)
            peak_vehicles_per_frame = max(peak_vehicles_per_frame, vehicles_in_frame)

            frame_detections.append(
                {
                    "frame_index": frame_idx,
                    "timestamp_sec": round(frame_idx / video_fps, 3),
                    "people_in_frame": people_in_frame,
                    "vehicles_in_frame": vehicles_in_frame,
                    "boxes": boxes_in_frame,
                }
            )

            if save_annotated:
                annotated_frame = draw_detections(
                    frame=frame,
                    detections=boxes_in_frame,
                    camera_id=canonical_cam,
                    people_in_frame=people_in_frame,
                    vehicles_in_frame=vehicles_in_frame,
                )
                if writer is not None:
                    writer.write(annotated_frame)

                activity_score = people_in_frame + vehicles_in_frame
                if best_preview_frame is None or activity_score > best_preview_score:
                    best_preview_score = activity_score
                    best_preview_frame = annotated_frame
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    processing_time = max(time.perf_counter() - start_time, 1e-6)
    proc_fps = round(frames_processed / processing_time, 2) if frames_processed > 0 else 0.0

    if save_annotated and best_preview_frame is not None:
        out_dir_path.mkdir(parents=True, exist_ok=True)
        preview_file = out_dir_path / f"{canonical_cam}_preview.jpg"
        cv2.imwrite(str(preview_file), best_preview_frame)
        preview_image_path = str(preview_file.resolve())

    result: Dict[str, Any] = {
        "camera_id": canonical_cam,
        "display_name": config.CAMERAS[canonical_cam].display_name,
        "video_path": str(src_path.resolve()),
        "video_filename": src_path.name,
        # Peak simultaneous count per frame (used for crowd density evaluation)
        "people_count": peak_people_per_frame,
        "vehicle_count": peak_vehicles_per_frame,
        # Cumulative per-frame detection counts (explicitly distinguished from unique tracks)
        "total_people_detections": total_people_detections,
        "total_vehicle_detections": total_vehicle_detections,
        "avg_people_per_frame": round(
            total_people_detections / frames_processed, 2
        )
        if frames_processed
        else 0.0,
        "avg_vehicles_per_frame": round(
            total_vehicle_detections / frames_processed, 2
        )
        if frames_processed
        else 0.0,
        "class_breakdown": class_breakdown,
        "frames_total": max(frames_read, total_frames_header),
        "frames_processed": frames_processed,
        "frame_stride": stride,
        "video_width": width,
        "video_height": height,
        "video_fps": round(video_fps, 2),
        "processing_time": round(processing_time, 4),
        "fps": proc_fps,
        "device": resolved_device,
        "conf_threshold": conf_threshold,
        "annotated_video_path": annotated_video_path,
        "preview_image_path": preview_image_path,
        "frame_detections": frame_detections,
        "status": "Completed",
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }

    if save_results:
        save_detection_result(result, results_dir=results_dir)

    return result


def save_detection_result(
    result: Dict[str, Any],
    results_dir: str | Path = config.DETECTIONS_DIR,
) -> Path:
    """Persist detection output JSON for a camera."""
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam_id = config.normalize_camera_id(result["camera_id"])
    target = out_dir / f"{cam_id}_latest.json"
    tmp = target.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    tmp.replace(target)
    return target


def load_latest_detection(
    camera_id: str,
    results_dir: str | Path = config.DETECTIONS_DIR,
) -> Optional[Dict[str, Any]]:
    """Load the latest persisted detection JSON for a camera, if present."""
    cam_id = config.normalize_camera_id(camera_id)
    target = Path(results_dir) / f"{cam_id}_latest.json"
    if not target.exists():
        return None
    try:
        with target.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def load_all_latest_detections(
    results_dir: str | Path = config.DETECTIONS_DIR,
) -> Dict[str, Dict[str, Any]]:
    """Load latest detection results for all cameras that have been processed."""
    loaded: Dict[str, Dict[str, Any]] = {}
    for cid in config.CAMERA_IDS:
        res = load_latest_detection(cid, results_dir=results_dir)
        if res is not None:
            loaded[cid] = res
    return loaded
