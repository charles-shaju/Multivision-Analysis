"""Sequential video processing baseline for MultiVision.

Processes Camera_1 through Camera_4 one after another in a single process using
the shared YOLO11n detection function `detection.detector.process_video`.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from detection.detector import process_video, resolve_device
from performance.metrics import SystemResourceMonitor


def run_sequential_processing(
    camera_videos: Dict[str, str | Path],
    model_path: str | Path = config.MODEL_PATH,
    conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = config.DEFAULT_IOU_THRESHOLD,
    imgsz: int = config.DEFAULT_IMGSZ,
    frame_stride: int = config.DEFAULT_FRAME_STRIDE,
    save_annotated: bool = True,
    output_dir: str | Path = config.ANNOTATED_OUTPUT_DIR,
    save_results: bool = True,
    results_dir: str | Path = config.DETECTIONS_DIR,
    device_strategy: str = config.DEFAULT_DEVICE_STRATEGY,
    use_model_cache: bool = True,
) -> Dict[str, Any]:
    """Process all assigned camera videos sequentially and record execution metrics."""
    ordered_items = [
        (cid, camera_videos[cid])
        for cid in config.CAMERA_IDS
        if cid in camera_videos and camera_videos[cid]
    ]
    # Also include any non-standard keys sorted deterministically if passed in tests.
    for cid, path in sorted(camera_videos.items()):
        if cid not in config.CAMERA_IDS and path:
            ordered_items.append((cid, path))

    resolved_device = resolve_device(device_strategy)
    monitor = SystemResourceMonitor(sample_interval_sec=0.25)
    monitor.start()

    per_camera_results: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}
    total_frames = 0
    total_people_detections = 0
    total_vehicle_detections = 0
    total_people_peak = 0
    total_vehicle_peak = 0

    wall_start = time.perf_counter()
    try:
        for cam_id, video_path in ordered_items:
            try:
                res = process_video(
                    video_path=video_path,
                    camera_id=cam_id,
                    model_path=model_path,
                    conf_threshold=conf_threshold,
                    iou_threshold=iou_threshold,
                    imgsz=imgsz,
                    frame_stride=frame_stride,
                    save_annotated=save_annotated,
                    output_dir=output_dir,
                    save_results=save_results,
                    results_dir=results_dir,
                    device=resolved_device,
                    use_model_cache=use_model_cache,
                )
                res["worker_pid"] = os.getpid()
                per_camera_results[cam_id] = res
                total_frames += int(res.get("frames_processed", 0))
                total_people_detections += int(res.get("total_people_detections", 0))
                total_vehicle_detections += int(res.get("total_vehicle_detections", 0))
                total_people_peak += int(res.get("people_count", 0))
                total_vehicle_peak += int(res.get("vehicle_count", 0))
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                errors[cam_id] = err_msg
                per_camera_results[cam_id] = {
                    "camera_id": cam_id,
                    "status": "Error",
                    "error": err_msg,
                    "people_count": 0,
                    "vehicle_count": 0,
                    "processing_time": 0.0,
                    "fps": 0.0,
                    "frames_processed": 0,
                    "worker_pid": os.getpid(),
                }
    finally:
        total_execution_time = max(time.perf_counter() - wall_start, 1e-6)
        telemetry = monitor.stop()

    aggregate_fps = round(total_frames / total_execution_time, 2) if total_frames > 0 else 0.0

    return {
        "mode": "sequential",
        "worker_count": 1,
        "device": resolved_device,
        "cameras_requested": [cid for cid, _ in ordered_items],
        "cameras_succeeded": [cid for cid, r in per_camera_results.items() if r.get("status") == "Completed"],
        "errors": errors,
        "total_execution_time": round(total_execution_time, 4),
        "total_frames_processed": total_frames,
        "aggregate_fps": aggregate_fps,
        "total_people_count": total_people_peak,
        "total_vehicle_count": total_vehicle_peak,
        "total_people_detections": total_people_detections,
        "total_vehicle_detections": total_vehicle_detections,
        "results": per_camera_results,
        "avg_cpu_percent": telemetry["avg_cpu_percent"],
        "peak_cpu_percent": telemetry["peak_cpu_percent"],
        "avg_memory_percent": telemetry["avg_memory_percent"],
        "peak_memory_mb": telemetry["peak_memory_mb"],
        "cpu_timeline": telemetry["samples"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
