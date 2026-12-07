"""Module 4: Python Multiprocessing Parallel Video Analysis Engine.

Distributes camera video processing tasks across multiple spawned worker
processes with hardware-aware thread budgeting, safe Windows entry guards,
exception isolation, and deterministic result ordering.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil
import torch

import config
from detection.detector import process_video, resolve_device
from performance.metrics import SystemResourceMonitor


def inspect_hardware_strategy(
    requested_workers: Optional[int] = None,
    device_strategy: str = config.DEFAULT_DEVICE_STRATEGY,
    task_count: int = 4,
) -> Dict[str, Any]:
    """Recommend worker and device settings based on CPU cores, RAM, and CUDA."""
    logical_cores = os.cpu_count() or 4
    physical_cores = psutil.cpu_count(logical=False) or max(1, logical_cores // 2)
    vm = psutil.virtual_memory()
    avail_ram_gb = round(vm.available / (1024 ** 3), 2)
    total_ram_gb = round(vm.total / (1024 ** 3), 2)

    cuda_available = torch.cuda.is_available()
    resolved_device = resolve_device(device_strategy)

    desired = requested_workers if requested_workers is not None else config.DEFAULT_WORKER_COUNT
    desired = max(1, min(int(desired), max(1, task_count), logical_cores))

    notes: List[str] = []
    if resolved_device.startswith("cuda") and desired > 2:
        notes.append(
            "Multiple workers targeting a single GPU share VRAM and CUDA streams; "
            "2 workers or CPU parallelism may yield lower memory contention."
        )
    if avail_ram_gb < 1.5 and desired > 2:
        notes.append(
            f"Available RAM is low ({avail_ram_gb} GB); spawning {desired} PyTorch workers "
            "increases memory pressure and model-loading overhead."
        )
    if task_count > 0 and desired > task_count:
        desired = task_count

    threads_per_worker = max(1, logical_cores // max(1, desired))
    return {
        "effective_workers": desired,
        "resolved_device": resolved_device,
        "cuda_available": cuda_available,
        "logical_cores": logical_cores,
        "physical_cores": physical_cores,
        "threads_per_worker": threads_per_worker,
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "notes": notes,
    }


def _init_worker(threads_per_worker: int) -> None:
    """Initialize each spawned worker process with safe OpenMP/PyTorch thread limits."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(config.YOLO_CONFIG_DIR))
    os.environ["OMP_NUM_THREADS"] = str(max(1, threads_per_worker))
    os.environ["MKL_NUM_THREADS"] = str(max(1, threads_per_worker))
    try:
        torch.set_num_threads(max(1, threads_per_worker))
    except Exception:
        pass


def _worker_process_task(task: Dict[str, Any]) -> Dict[str, Any]:
    """Top-level picklable worker function executed inside a child process."""
    cam_id = task["camera_id"]
    try:
        res = process_video(
            video_path=task["video_path"],
            camera_id=cam_id,
            model_path=task["model_path"],
            conf_threshold=task["conf_threshold"],
            iou_threshold=task["iou_threshold"],
            imgsz=task["imgsz"],
            frame_stride=task["frame_stride"],
            save_annotated=task["save_annotated"],
            output_dir=task["output_dir"],
            save_results=task["save_results"],
            results_dir=task["results_dir"],
            device=task["device"],
            use_model_cache=task.get("use_model_cache", True),
        )
        res["worker_pid"] = os.getpid()
        return res
    except Exception as exc:
        return {
            "camera_id": cam_id,
            "status": "Error",
            "error": f"{type(exc).__name__}: {exc}",
            "people_count": 0,
            "vehicle_count": 0,
            "processing_time": 0.0,
            "fps": 0.0,
            "frames_processed": 0,
            "worker_pid": os.getpid(),
        }


def run_parallel_processing(
    camera_videos: Dict[str, str | Path],
    num_workers: Optional[int] = None,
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
    """Process assigned camera videos in parallel using Python multiprocessing."""
    ordered_items: List[Tuple[str, str | Path]] = [
        (cid, camera_videos[cid])
        for cid in config.CAMERA_IDS
        if cid in camera_videos and camera_videos[cid]
    ]
    for cid, path in sorted(camera_videos.items()):
        if cid not in config.CAMERA_IDS and path:
            ordered_items.append((cid, path))

    hw = inspect_hardware_strategy(
        requested_workers=num_workers,
        device_strategy=device_strategy,
        task_count=len(ordered_items),
    )
    effective_workers = hw["effective_workers"]
    resolved_device = hw["resolved_device"]
    threads_per_worker = hw["threads_per_worker"]

    tasks: List[Dict[str, Any]] = []
    for cam_id, video_path in ordered_items:
        tasks.append(
            {
                "camera_id": cam_id,
                "video_path": str(video_path),
                "model_path": str(model_path),
                "conf_threshold": float(conf_threshold),
                "iou_threshold": float(iou_threshold),
                "imgsz": int(imgsz),
                "frame_stride": int(frame_stride),
                "save_annotated": bool(save_annotated),
                "output_dir": str(output_dir),
                "save_results": bool(save_results),
                "results_dir": str(results_dir),
                "device": resolved_device,
                "use_model_cache": bool(use_model_cache),
            }
        )

    monitor = SystemResourceMonitor(sample_interval_sec=0.25)
    monitor.start()

    raw_results: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, str] = {}
    worker_pids = set()

    wall_start = time.perf_counter()
    try:
        if tasks:
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=effective_workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(threads_per_worker,),
            ) as executor:
                future_to_cam = {
                    executor.submit(_worker_process_task, task): task["camera_id"]
                    for task in tasks
                }
                for future in as_completed(future_to_cam):
                    cam_id = future_to_cam[future]
                    # Prevent duplicate collection
                    if cam_id in raw_results:
                        continue
                    try:
                        res = future.result()
                    except Exception as exc:
                        res = {
                            "camera_id": cam_id,
                            "status": "Error",
                            "error": f"Worker crashed ({type(exc).__name__}: {exc})",
                            "people_count": 0,
                            "vehicle_count": 0,
                            "processing_time": 0.0,
                            "fps": 0.0,
                            "frames_processed": 0,
                        }
                    raw_results[cam_id] = res
                    if res.get("worker_pid"):
                        worker_pids.add(res["worker_pid"])
                    if res.get("status") != "Completed":
                        errors[cam_id] = res.get("error", "Unknown worker error")
    finally:
        total_execution_time = max(time.perf_counter() - wall_start, 1e-6)
        telemetry = monitor.stop()

    # Preserve deterministic camera ID ordering
    per_camera_results: Dict[str, Dict[str, Any]] = {}
    for cam_id, _ in ordered_items:
        if cam_id in raw_results:
            per_camera_results[cam_id] = raw_results[cam_id]

    total_frames = sum(int(r.get("frames_processed", 0)) for r in per_camera_results.values())
    total_people_detections = sum(
        int(r.get("total_people_detections", 0)) for r in per_camera_results.values()
    )
    total_vehicle_detections = sum(
        int(r.get("total_vehicle_detections", 0)) for r in per_camera_results.values()
    )
    total_people_peak = sum(int(r.get("people_count", 0)) for r in per_camera_results.values())
    total_vehicle_peak = sum(int(r.get("vehicle_count", 0)) for r in per_camera_results.values())
    aggregate_fps = round(total_frames / total_execution_time, 2) if total_frames > 0 else 0.0

    return {
        "mode": "parallel",
        "worker_count": effective_workers,
        "threads_per_worker": threads_per_worker,
        "worker_pids": sorted(worker_pids),
        "device": resolved_device,
        "hardware_notes": hw["notes"],
        "cameras_requested": [cid for cid, _ in ordered_items],
        "cameras_succeeded": [
            cid for cid, r in per_camera_results.items() if r.get("status") == "Completed"
        ],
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


if __name__ == "__main__":
    # Windows-safe multiprocessing entry guard for direct CLI execution.
    import argparse
    import json
    from source.video_upload import get_ready_video_paths

    parser = argparse.ArgumentParser(description="Run MultiVision parallel processing")
    parser.add_argument("--workers", type=int, default=config.DEFAULT_WORKER_COUNT)
    parser.add_argument("--stride", type=int, default=config.DEFAULT_FRAME_STRIDE)
    parser.add_argument("--conf", type=float, default=config.DEFAULT_CONF_THRESHOLD)
    parser.add_argument("--device", default=config.DEFAULT_DEVICE_STRATEGY)
    args = parser.parse_args()

    videos = get_ready_video_paths()
    if not videos:
        print("No valid videos found in videos/camera_1..4.")
    else:
        summary = run_parallel_processing(
            videos,
            num_workers=args.workers,
            frame_stride=args.stride,
            conf_threshold=args.conf,
            device_strategy=args.device,
        )
        print(
            json.dumps(
                {
                    k: v
                    for k, v in summary.items()
                    if k not in {"results", "cpu_timeline"}
                },
                indent=2,
            )
        )
