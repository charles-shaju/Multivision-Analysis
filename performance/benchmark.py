"""Module 7: Benchmarking Engine for MultiVision.

Executes the exact same camera video set, YOLO11n model, thresholds, and
frame-processing configuration under sequential and parallel modes, computes
actual speedup and parallel efficiency, evaluates alerts, and persists JSON/CSV
benchmark histories.
"""

from __future__ import annotations

import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import config
from analytics.crowd_monitor import evaluate_all_and_record
from analytics.crowd_config import load_crowd_config
from analytics.tabular import write_rows_to_csv
from parallel.multiprocessing_engine import run_parallel_processing
from performance.metrics import summarize_comparison
from performance.sequential import run_sequential_processing

BENCHMARK_HISTORY_JSON = "benchmark_history.json"
BENCHMARK_LATEST_JSON = "benchmark_latest.json"
BENCHMARK_HISTORY_CSV = "benchmark_history.csv"


def load_benchmark_history(
    benchmarks_dir: str | Path = config.BENCHMARKS_DIR,
) -> List[Dict[str, Any]]:
    """Load persisted benchmark runs (newest first)."""
    path = Path(benchmarks_dir) / BENCHMARK_HISTORY_JSON
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def load_latest_benchmark(
    benchmarks_dir: str | Path = config.BENCHMARKS_DIR,
) -> Optional[Dict[str, Any]]:
    """Load the most recent benchmark summary JSON, if available."""
    path = Path(benchmarks_dir) / BENCHMARK_LATEST_JSON
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _save_benchmark_artifacts(
    record: Dict[str, Any],
    benchmarks_dir: str | Path = config.BENCHMARKS_DIR,
) -> None:
    out_dir = Path(benchmarks_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    latest_path = out_dir / BENCHMARK_LATEST_JSON
    tmp_latest = latest_path.with_suffix(".tmp")
    with tmp_latest.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    tmp_latest.replace(latest_path)

    history = load_benchmark_history(out_dir)
    history.insert(0, record)
    history = history[:100]

    hist_path = out_dir / BENCHMARK_HISTORY_JSON
    tmp_hist = hist_path.with_suffix(".tmp")
    with tmp_hist.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    tmp_hist.replace(hist_path)

    csv_rows = [
        {
            "run_id": item.get("run_id"),
            "timestamp": item.get("timestamp"),
            "cameras_count": item.get("cameras_count"),
            "worker_count": item.get("comparison", {}).get("worker_count"),
            "device": item.get("device"),
            "frame_stride": item.get("config", {}).get("frame_stride"),
            "conf_threshold": item.get("config", {}).get("conf_threshold"),
            "imgsz": item.get("config", {}).get("imgsz"),
            "frames_processed": item.get("frames_processed"),
            "sequential_execution_time_s": item.get("comparison", {}).get("sequential_execution_time"),
            "parallel_execution_time_s": item.get("comparison", {}).get("parallel_execution_time"),
            "sequential_fps": item.get("comparison", {}).get("sequential_fps"),
            "parallel_fps": item.get("comparison", {}).get("parallel_fps"),
            "speedup": item.get("comparison", {}).get("speedup"),
            "parallel_efficiency_pct": item.get("comparison", {}).get("parallel_efficiency_pct"),
            "sequential_avg_cpu_pct": item.get("comparison", {}).get("sequential_avg_cpu_pct"),
            "parallel_avg_cpu_pct": item.get("comparison", {}).get("parallel_avg_cpu_pct"),
            "sequential_peak_mem_mb": item.get("comparison", {}).get("sequential_peak_mem_mb"),
            "parallel_peak_mem_mb": item.get("comparison", {}).get("parallel_peak_mem_mb"),
        }
        for item in history
    ]
    write_rows_to_csv(csv_rows, out_dir / BENCHMARK_HISTORY_CSV)


def run_benchmark(
    camera_videos: Dict[str, str | Path],
    num_workers: int = config.DEFAULT_WORKER_COUNT,
    model_path: str | Path = config.MODEL_PATH,
    conf_threshold: float = config.DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = config.DEFAULT_IOU_THRESHOLD,
    imgsz: int = config.DEFAULT_IMGSZ,
    frame_stride: int = config.DEFAULT_FRAME_STRIDE,
    save_annotated: bool = True,
    device_strategy: str = config.DEFAULT_DEVICE_STRATEGY,
    output_dir: str | Path = config.ANNOTATED_OUTPUT_DIR,
    results_dir: str | Path = config.DETECTIONS_DIR,
    alerts_dir: str | Path = config.ALERTS_DIR,
    benchmarks_dir: str | Path = config.BENCHMARKS_DIR,
    alert_config_path: str | Path = config.ALERT_CONFIG_PATH,
    repeats: int = 1,
) -> Dict[str, Any]:
    """Run identical workloads sequentially and in parallel and persist benchmark metrics."""
    if not camera_videos:
        raise ValueError("No camera videos provided for benchmarking.")

    runs: List[Dict[str, Any]] = []
    repeat_count = max(1, int(repeats))

    for rep in range(1, repeat_count + 1):
        with tempfile.TemporaryDirectory(prefix="mv_seq_bench_") as seq_tmp_dir:
            seq_out_dir = Path(seq_tmp_dir) / "annotated"
            seq_res_dir = Path(seq_tmp_dir) / "detections"

            # Run sequential baseline with identical I/O and processing config
            seq_summary = run_sequential_processing(
                camera_videos=camera_videos,
                model_path=model_path,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                imgsz=imgsz,
                frame_stride=frame_stride,
                save_annotated=save_annotated,
                output_dir=seq_out_dir,
                save_results=True,
                results_dir=seq_res_dir,
                device_strategy=device_strategy,
                use_model_cache=False,
            )

        # Brief cooldown so CPU/thermal state settles between passes
        time.sleep(0.3)

        par_summary = run_parallel_processing(
            camera_videos=camera_videos,
            num_workers=num_workers,
            model_path=model_path,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            imgsz=imgsz,
            frame_stride=frame_stride,
            save_annotated=save_annotated,
            output_dir=output_dir,
            save_results=True,
            results_dir=results_dir,
            device_strategy=device_strategy,
            use_model_cache=False,
        )

        comparison = summarize_comparison(seq_summary, par_summary)
        new_alerts = evaluate_all_and_record(
            par_summary["results"],
            alerts_dir=alerts_dir,
            config_path=alert_config_path,
            append_history=(rep == repeat_count),
        )

        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_r{rep}"
        record: Dict[str, Any] = {
            "run_id": run_id,
            "repeat_index": rep,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cameras_count": len(camera_videos),
            "cameras": list(par_summary.get("cameras_requested", [])),
            "device": par_summary.get("device"),
            "frames_processed": par_summary.get("total_frames_processed", 0),
            "config": {
                "model": Path(model_path).name,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "imgsz": imgsz,
                "frame_stride": frame_stride,
                "classes": list(config.TARGET_CLASSES.values()),
            },
            "comparison": comparison,
            "sequential": {
                "total_execution_time": seq_summary["total_execution_time"],
                "aggregate_fps": seq_summary["aggregate_fps"],
                "total_frames_processed": seq_summary["total_frames_processed"],
                "avg_cpu_percent": seq_summary["avg_cpu_percent"],
                "peak_cpu_percent": seq_summary["peak_cpu_percent"],
                "peak_memory_mb": seq_summary["peak_memory_mb"],
                "cpu_timeline": seq_summary["cpu_timeline"],
                "per_camera": {
                    cid: {
                        "processing_time": r.get("processing_time", 0.0),
                        "fps": r.get("fps", 0.0),
                        "frames_processed": r.get("frames_processed", 0),
                    }
                    for cid, r in seq_summary["results"].items()
                },
            },
            "parallel": {
                "worker_count": par_summary["worker_count"],
                "threads_per_worker": par_summary.get("threads_per_worker"),
                "worker_pids": par_summary.get("worker_pids", []),
                "hardware_notes": par_summary.get("hardware_notes", []),
                "total_execution_time": par_summary["total_execution_time"],
                "aggregate_fps": par_summary["aggregate_fps"],
                "total_frames_processed": par_summary["total_frames_processed"],
                "avg_cpu_percent": par_summary["avg_cpu_percent"],
                "peak_cpu_percent": par_summary["peak_cpu_percent"],
                "peak_memory_mb": par_summary["peak_memory_mb"],
                "cpu_timeline": par_summary["cpu_timeline"],
                "per_camera": {
                    cid: {
                        "processing_time": r.get("processing_time", 0.0),
                        "fps": r.get("fps", 0.0),
                        "frames_processed": r.get("frames_processed", 0),
                        "worker_pid": r.get("worker_pid"),
                    }
                    for cid, r in par_summary["results"].items()
                },
            },
            "alerts_generated": len(new_alerts),
        }
        _save_benchmark_artifacts(record, benchmarks_dir=benchmarks_dir)
        runs.append(record)

    return runs[-1]


if __name__ == "__main__":
    import argparse
    from source.video_upload import get_ready_video_paths

    parser = argparse.ArgumentParser(description="Run MultiVision Sequential vs Parallel Benchmark")
    parser.add_argument("--workers", type=int, default=config.DEFAULT_WORKER_COUNT)
    parser.add_argument("--stride", type=int, default=config.DEFAULT_FRAME_STRIDE)
    parser.add_argument("--conf", type=float, default=config.DEFAULT_CONF_THRESHOLD)
    parser.add_argument("--imgsz", type=int, default=config.DEFAULT_IMGSZ)
    parser.add_argument("--device", default=config.DEFAULT_DEVICE_STRATEGY)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-annotated", action="store_true")
    args = parser.parse_args()

    videos = get_ready_video_paths()
    if len(videos) < 1:
        print("No valid videos found in videos/camera_1..4.")
    else:
        latest = run_benchmark(
            camera_videos=videos,
            num_workers=args.workers,
            frame_stride=args.stride,
            conf_threshold=args.conf,
            imgsz=args.imgsz,
            device_strategy=args.device,
            save_annotated=not args.no_annotated,
            repeats=args.repeats,
        )
        print(json.dumps(latest["comparison"], indent=2))
