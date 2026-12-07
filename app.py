"""MultiVision — Centralized Streamlit Surveillance & Parallel Analysis Dashboard."""

from __future__ import annotations

import os

import streamlit as st

import config
from analytics.crowd_monitor import evaluate_all_and_record
from dashboard import alerts, camera_monitor, live_cameras, overview, performance, system_info
from dashboard.theme import inject_theme
from parallel.multiprocessing_engine import run_parallel_processing
from performance.benchmark import run_benchmark
from performance.sequential import run_sequential_processing
from source.video_upload import get_ready_video_paths

PAGES = {
    "Overview Dashboard": overview.render,
    "Camera Monitoring": camera_monitor.render,
    "Live Cameras": live_cameras.render,
    "Alerts & Notifications": alerts.render,
    "Performance Analysis": performance.render,
    "System Information": system_info.render,
}


def _render_sidebar() -> str:
    st.sidebar.markdown("## MultiVision")
    st.sidebar.caption("Distributed Multi-Camera Parallel Analysis")

    selected_page = st.sidebar.radio("Navigation", list(PAGES.keys()), index=0)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Processing Controls")

    max_workers = max(1, min(8, os.cpu_count() or 4))
    workers = st.sidebar.slider(
        "Parallel Workers",
        min_value=1,
        max_value=max_workers,
        value=min(config.DEFAULT_WORKER_COUNT, max_workers),
        help="Number of Python multiprocessing worker processes.",
    )
    device_strategy = st.sidebar.selectbox(
        "Compute Strategy",
        options=["auto", "cpu", "cuda"],
        index=0,
    )
    frame_stride = st.sidebar.slider(
        "Frame Stride",
        min_value=1,
        max_value=5,
        value=config.DEFAULT_FRAME_STRIDE,
        help="Process every Nth frame (kept identical between Sequential and Parallel in benchmarks).",
    )
    conf_threshold = st.sidebar.slider(
        "YOLO11n Confidence",
        min_value=0.15,
        max_value=0.85,
        value=config.DEFAULT_CONF_THRESHOLD,
        step=0.05,
    )
    save_annotated = st.sidebar.checkbox("Save Annotated Videos", value=True)

    ready_videos = get_ready_video_paths()
    st.sidebar.caption(f"Ready Videos: {len(ready_videos)} / {len(config.CAMERA_IDS)}")

    col_s, col_p = st.sidebar.columns(2)
    if col_s.button("Run Sequential", use_container_width=True):
        if not ready_videos:
            st.sidebar.error("Assign at least one video first.")
        else:
            st.session_state["processing_status"] = "Running Sequential..."
            with st.spinner("Running Sequential YOLO11n pipeline..."):
                seq = run_sequential_processing(
                    camera_videos=ready_videos,
                    conf_threshold=conf_threshold,
                    frame_stride=frame_stride,
                    save_annotated=save_annotated,
                    device_strategy=device_strategy,
                )
                evaluate_all_and_record(seq["results"])
            st.session_state["processing_status"] = "Completed (Sequential)"
            st.sidebar.success(f"Done in {seq['total_execution_time']:.2f}s ({seq['aggregate_fps']:.2f} FPS)")
            st.rerun()

    if col_p.button("Run Parallel", use_container_width=True):
        if not ready_videos:
            st.sidebar.error("Assign at least one video first.")
        else:
            st.session_state["processing_status"] = f"Running Parallel ({workers}w)..."
            with st.spinner(f"Running Parallel YOLO11n across {workers} workers..."):
                par = run_parallel_processing(
                    camera_videos=ready_videos,
                    num_workers=workers,
                    conf_threshold=conf_threshold,
                    frame_stride=frame_stride,
                    save_annotated=save_annotated,
                    device_strategy=device_strategy,
                )
                evaluate_all_and_record(par["results"])
            st.session_state["processing_status"] = f"Completed (Parallel {workers}w)"
            st.sidebar.success(f"Done in {par['total_execution_time']:.2f}s ({par['aggregate_fps']:.2f} FPS)")
            st.rerun()

    if st.sidebar.button("Run Full Benchmark", type="primary", use_container_width=True):
        if not ready_videos:
            st.sidebar.error("Assign at least one video first.")
        else:
            st.session_state["processing_status"] = "Benchmarking Seq vs Par..."
            with st.spinner("Running Sequential vs Parallel Benchmark (real measurements)..."):
                bench = run_benchmark(
                    camera_videos=ready_videos,
                    num_workers=workers,
                    conf_threshold=conf_threshold,
                    frame_stride=frame_stride,
                    save_annotated=save_annotated,
                    device_strategy=device_strategy,
                )
            comp = bench["comparison"]
            st.session_state["processing_status"] = "Benchmark Completed"
            st.sidebar.success(
                f"Seq: {comp['sequential_execution_time']:.2f}s | "
                f"Par: {comp['parallel_execution_time']:.2f}s | "
                f"Speedup: {comp['speedup']:.2f}x"
            )
            st.rerun()

    return selected_page


def main() -> None:
    st.set_page_config(
        page_title="MultiVision | Distributed Multi-Camera Analysis",
        page_icon="📹",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    config.ensure_project_directories()
    inject_theme()
    page_name = _render_sidebar()
    PAGES[page_name]()


if __name__ == "__main__":
    main()
