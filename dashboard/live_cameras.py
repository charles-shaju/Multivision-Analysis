"""Live RTSP camera monitoring and parallel YOLO inference page."""

from __future__ import annotations

from typing import Dict

import streamlit as st

import config
from dashboard.theme import render_page_banner
from source.live_stream import LiveStreamManager


def _default_stream_urls() -> Dict[str, str]:
    return {
        camera_id: f"rtsp://127.0.0.1:8554/camera{index}"
        for index, camera_id in enumerate(config.CAMERA_IDS, start=1)
    }


@st.fragment(run_every=0.5)
def _render_live_frames() -> None:
    manager: LiveStreamManager | None = st.session_state.get("live_stream_manager")
    if manager is None:
        st.info("Enter RTSP stream addresses and start live processing.")
        return

    snapshots = manager.snapshots()
    columns = st.columns(2)
    for index, camera_id in enumerate(config.CAMERA_IDS):
        snapshot = snapshots.get(camera_id)
        if snapshot is None:
            continue

        with columns[index % 2]:
            st.markdown(f"### {config.CAMERAS[camera_id].short_name} ({camera_id})")
            st.caption(f"Stream status: {snapshot['status']}")
            if snapshot["frame"] is not None:
                st.image(
                    snapshot["frame"],
                    channels="BGR",
                    use_container_width=True,
                )
                people, vehicles, fps = st.columns(3)
                people.metric("People", snapshot["people_count"])
                vehicles.metric("Vehicles", snapshot["vehicle_count"])
                fps.metric("Inference FPS", snapshot["inference_fps"])
            if snapshot["error"]:
                st.error(snapshot["error"])
            elif snapshot["frame"] is None:
                st.info("Waiting for a frame from this camera.")


def render() -> None:
    render_page_banner(
        "Live Camera Monitoring",
        "Receive RTSP feeds and run YOLO inference concurrently across connected cameras.",
    )
    st.caption(
        "Start an RTSP server such as MediaMTX and publish each Windows webcam to a "
        "unique path (camera1 through camera4) before connecting here."
    )

    default_urls = _default_stream_urls()
    with st.form("live_camera_settings"):
        st.subheader("Camera RTSP addresses")
        stream_urls = {
            camera_id: st.text_input(
                f"{config.CAMERAS[camera_id].display_name} RTSP URL",
                value=default_urls[camera_id],
                key=f"live_url_{camera_id}",
            )
            for camera_id in config.CAMERA_IDS
        }
        col_conf, col_stride, col_device = st.columns(3)
        with col_conf:
            conf_threshold = st.slider(
                "YOLO confidence",
                min_value=0.15,
                max_value=0.85,
                value=config.DEFAULT_CONF_THRESHOLD,
                step=0.05,
            )
        with col_stride:
            frame_stride = st.slider(
                "Process every Nth frame",
                min_value=1,
                max_value=5,
                value=1,
                help="Increase this if inference cannot keep up with incoming streams.",
            )
        with col_device:
            device_strategy = st.selectbox(
                "Compute device",
                options=["auto", "cpu", "cuda"],
            )
        start = st.form_submit_button("Connect and start live processing", type="primary")

    if start:
        existing_manager: LiveStreamManager | None = st.session_state.pop(
            "live_stream_manager", None
        )
        if existing_manager is not None:
            existing_manager.stop()

        manager = LiveStreamManager(
            streams=stream_urls,
            conf_threshold=conf_threshold,
            frame_stride=frame_stride,
            device_strategy=device_strategy,
        )
        try:
            manager.start()
        except ValueError as exc:
            st.error(str(exc))
        else:
            st.session_state["live_stream_manager"] = manager
            st.success("Live processing started. Camera status and frames update automatically.")

    if st.button("Stop live processing"):
        manager = st.session_state.pop("live_stream_manager", None)
        if manager is not None:
            manager.stop()
        st.info("Live processing stopped.")

    _render_live_frames()
