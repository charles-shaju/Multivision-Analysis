"""Page 3: Crowd Monitoring & Restricted-Zone Intrusion Alerts."""

from __future__ import annotations

from typing import Any, Dict, List

import streamlit as st

import config
from analytics.crowd_config import load_crowd_config, save_crowd_config
from analytics.crowd_monitor import (
    clear_alert_history,
    evaluate_all_and_record,
    load_alert_history,
)
from dashboard.theme import render_data_table, render_kpi_card, render_page_banner, status_badge
from detection.detector import load_all_latest_detections


def render() -> None:
    render_page_banner(
        "Crowd Density Alerts",
        "Configure per-camera crowd thresholds and inspect triggered alerts.",
    )

    crowd_cfg = load_crowd_config()
    history = load_alert_history()

    render_kpi_card(
        "High Crowd Density Alerts",
        str(len(history)),
        "People count exceeded threshold",
    )

    with st.expander("Configure Crowd Thresholds", expanded=False):
        selected_cam = st.selectbox(
            "Select Camera to Configure",
            config.CAMERA_IDS,
            format_func=lambda cid: config.CAMERAS[cid].display_name,
        )
        cam_cfg = crowd_cfg[selected_cam]
        new_threshold = st.number_input(
            "Max Crowd Threshold (simultaneous people)",
            min_value=1,
            max_value=500,
            value=int(cam_cfg.get("crowd_threshold", 5)),
        )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save Crowd Threshold", type="primary"):
                crowd_cfg[selected_cam] = {"crowd_threshold": int(new_threshold)}
                save_crowd_config(crowd_cfg)
                st.success(f"Saved crowd threshold for {selected_cam}.")
        with b2:
            if st.button("Re-evaluate Alerts on Latest Detections"):
                detections = load_all_latest_detections()
                if not detections:
                    st.warning("No detection results available yet.")
                else:
                    new_events = evaluate_all_and_record(detections, append_history=True)
                    st.success(f"Evaluation complete: {len(new_events)} alert(s) generated.")
                    st.rerun()

    st.subheader("Alert History & Filtering")
    f1, f2 = st.columns([1.2, 0.8])
    with f1:
        cam_filter = st.multiselect(
            "Filter by Camera ID",
            options=config.CAMERA_IDS,
            default=config.CAMERA_IDS,
        )
    with f2:
        st.write("")
        st.write("")
        if st.button("Clear Alert History"):
            clear_alert_history()
            st.success("Alert history cleared.")
            st.rerun()

    filtered: List[Dict[str, Any]] = [
        a
        for a in history
        if a.get("camera_id") in cam_filter
    ]

    if not filtered:
        st.info("No alerts match the selected filters.")
        return

    table_rows = [
        {
            "Camera ID": a.get("camera_id"),
            "Alert Type": a.get("alert_type"),
            "Severity": a.get("severity"),
            "Video Time (s)": a.get("video_timestamp_sec"),
            "Timestamp (UTC)": a.get("timestamp"),
            "Message": a.get("message"),
        }
        for a in filtered
    ]
    render_data_table(table_rows)

    st.markdown("### Latest Alert Feed")
    for item in filtered[:12]:
        badge = status_badge(item.get("severity", "HIGH"))
        st.markdown(
            f"""
            <div class="mv-card">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <span><strong>{item.get('camera_id')}</strong> — {item.get('alert_type')}</span>
                    {badge}
                </div>
                <div style="margin-top:6px;color:#E2E8F0;">{item.get('message')}</div>
                <div style="margin-top:4px;font-size:0.78rem;color:#94A3B8;">
                    Video t={item.get('video_timestamp_sec', 0)}s | Logged: {item.get('timestamp')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
