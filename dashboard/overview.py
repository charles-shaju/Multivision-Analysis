"""Page 1: MultiVision Overview Dashboard."""

from __future__ import annotations

from typing import Any, Dict, List

import plotly.graph_objects as go
import streamlit as st

import config
from analytics.crowd_monitor import load_alert_history
from dashboard.theme import (
    apply_dark_plotly_layout,
    render_data_table,
    render_kpi_card,
    render_page_banner,
    status_badge,
)
from detection.detector import load_all_latest_detections
from performance.benchmark import load_latest_benchmark
from source.video_upload import get_all_camera_videos, get_ready_video_paths


def render() -> None:
    render_page_banner(
        "MultiVision Control Room — Overview",
        "Distributed Multi-Camera Surveillance & Parallel Video Analysis System (YOLO11n + Multiprocessing)",
    )

    videos = get_all_camera_videos()
    ready_paths = get_ready_video_paths()
    detections = load_all_latest_detections()
    alerts = load_alert_history()
    latest_bench = load_latest_benchmark()

    total_people_peak = sum(int(d.get("people_count", 0)) for d in detections.values())
    total_vehicle_peak = sum(int(d.get("vehicle_count", 0)) for d in detections.values())
    total_people_det = sum(int(d.get("total_people_detections", 0)) for d in detections.values())
    total_vehicle_det = sum(int(d.get("total_vehicle_detections", 0)) for d in detections.values())

    proc_status = st.session_state.get("processing_status", "Idle")
    if proc_status == "Idle" and detections:
        proc_status = "Completed"

    seq_time_str = (
        f"{latest_bench['comparison']['sequential_execution_time']:.2f} s"
        if latest_bench
        else "Not Run"
    )
    par_time_str = (
        f"{latest_bench['comparison']['parallel_execution_time']:.2f} s"
        if latest_bench
        else "Not Run"
    )
    speedup_sub = (
        f"Speedup: {latest_bench['comparison']['speedup']:.2f}x "
        f"({latest_bench['comparison']['worker_count']} workers)"
        if latest_bench
        else "Run Benchmark to measure"
    )

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total People Detected",
            str(total_people_peak),
            f"Peak simultaneous | {total_people_det} frame detections",
        )
    with c2:
        render_kpi_card(
            "Total Vehicles Detected",
            str(total_vehicle_peak),
            f"Peak simultaneous | {total_vehicle_det} frame detections",
        )
    with c3:
        render_kpi_card(
            "Cameras Configured",
            f"{len(ready_paths)} / {len(config.CAMERA_IDS)}",
            "Active videos ready for analysis",
        )
    with c4:
        render_kpi_card(
            "Total Alerts Logged",
            str(len(alerts)),
            "Crowd density alerts",
        )

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.markdown(
            f"""
            <div class="mv-card">
                <div class="mv-kpi-label">Processing Status</div>
                <div style="margin-top:6px;">{status_badge(proc_status)}</div>
                <div class="mv-kpi-sub" style="margin-top:8px;">{len(detections)} / {len(config.CAMERA_IDS)} cameras analyzed</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c6:
        render_kpi_card("Sequential Execution Time", seq_time_str, "Single-process baseline")
    with c7:
        render_kpi_card("Parallel Execution Time", par_time_str, speedup_sub)
    with c8:
        eff_val = (
            f"{latest_bench['comparison']['parallel_efficiency_pct']:.1f}%"
            if latest_bench
            else "N/A"
        )
        render_kpi_card("Parallel Efficiency", eff_val, "Speedup / Workers × 100")

    st.markdown("---")

    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        st.subheader("Camera Feed Summary")
        summary_rows: List[Dict[str, Any]] = []
        for v in videos:
            cid = v["camera_id"]
            det = detections.get(cid, {})
            summary_rows.append(
                {
                    "Camera ID": cid,
                    "Location": v.get("display_name", cid),
                    "Video File": v.get("filename") or "None",
                    "Upload Status": v.get("upload_status", "Missing"),
                    "Analysis Status": det.get("status", "Pending"),
                    "People (Peak)": det.get("people_count", 0),
                    "Vehicles (Peak)": det.get("vehicle_count", 0),
                    "Proc FPS": det.get("fps", 0.0),
                    "Proc Time (s)": det.get("processing_time", 0.0),
                }
            )
        render_data_table(summary_rows)

        if detections:
            cams = [cid for cid in config.CAMERA_IDS if cid in detections]
            people_vals = [detections[cid].get("people_count", 0) for cid in cams]
            vehicle_vals = [detections[cid].get("vehicle_count", 0) for cid in cams]
            fig = go.Figure(
                data=[
                    go.Bar(name="People (Peak)", x=cams, y=people_vals, marker_color="#34D399"),
                    go.Bar(name="Vehicles (Peak)", x=cams, y=vehicle_vals, marker_color="#38BDF8"),
                ]
            )
            fig.update_layout(barmode="group")
            apply_dark_plotly_layout(fig, "Detected People & Vehicles by Camera", height=320)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info(
                "No detection results yet. Assign videos on **Camera Monitoring** "
                "and run **Sequential**, **Parallel**, or **Benchmark** from the sidebar."
            )

    with right_col:
        st.subheader("Recent Surveillance Alerts")
        if alerts:
            for item in alerts[:6]:
                badge = status_badge(item.get("severity", "HIGH"))
                st.markdown(
                    f"""
                    <div class="mv-card">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <strong>{item.get('camera_id', '')} — {item.get('alert_type', '')}</strong>
                            {badge}
                        </div>
                        <div style="color:#CBD5E1;font-size:0.88rem;margin-top:6px;">{item.get('message', '')}</div>
                        <div style="color:#64748B;font-size:0.76rem;margin-top:4px;">Logged: {item.get('timestamp', '')}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.success("No active crowd density alerts.")
