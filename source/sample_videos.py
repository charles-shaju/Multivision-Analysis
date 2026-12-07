"""Sample test video generator using Ultralytics' bundled test images.

Generates 4 short MP4 clips (640x480, 15 fps, 60 frames = 4.0s each) inside
videos/camera_1..4 so MultiVision can be demonstrated and benchmarked
end-to-end out of the box without fabricating detection outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import cv2
import numpy as np
import ultralytics

import config
from source.video_upload import register_camera_video


def _load_ultralytics_assets() -> tuple[np.ndarray, np.ndarray]:
    assets_dir = Path(ultralytics.__file__).resolve().parent / "assets"
    bus = cv2.imread(str(assets_dir / "bus.jpg"))
    zidane = cv2.imread(str(assets_dir / "zidane.jpg"))
    if bus is None or zidane is None:
        raise FileNotFoundError(f"Expected bus.jpg and zidane.jpg inside {assets_dir}")
    return bus, zidane


def _compose_surveillance_frame(
    base_img: np.ndarray,
    frame_idx: int,
    total_frames: int,
    width: int = 640,
    height: int = 480,
    overlay_img: np.ndarray | None = None,
    camera_label: str = "",
) -> np.ndarray:
    canvas = cv2.resize(base_img, (width, height), interpolation=cv2.INTER_AREA)

    # Subtle horizontal pan/crop oscillation so each frame differs realistically.
    shift_x = int(18 * np.sin(2.0 * np.pi * frame_idx / max(total_frames, 1)))
    mat = np.float32([[1, 0, shift_x], [0, 1, 0]])
    canvas = cv2.warpAffine(canvas, mat, (width, height), borderMode=cv2.BORDER_REFLECT)

    if overlay_img is not None:
        # Place a secondary figure moving across the lower region.
        ov_h, ov_w = 180, 220
        resized_ov = cv2.resize(overlay_img, (ov_w, ov_h), interpolation=cv2.INTER_AREA)
        x_pos = int((width - ov_w) * (frame_idx / max(total_frames - 1, 1)))
        y_pos = height - ov_h - 15
        canvas[y_pos : y_pos + ov_h, x_pos : x_pos + ov_w] = resized_ov

    cv2.putText(
        canvas,
        f"{camera_label} | FRAME {frame_idx:03d}",
        (14, height - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 235, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def generate_demo_videos(
    frames_per_video: int = 60,
    fps: float = 15.0,
    width: int = 640,
    height: int = 480,
) -> Dict[str, Dict]:
    """Create 4 demo MP4 files in videos/camera_1..4 and register them."""
    config.ensure_project_directories()
    bus_img, zidane_img = _load_ultralytics_assets()

    scenarios = {
        "Camera_1": ("camera_1_entrance.mp4", bus_img, zidane_img),
        "Camera_2": ("camera_2_corridor.mp4", zidane_img, None),
        "Camera_3": ("camera_3_parking.mp4", bus_img, None),
        "Camera_4": ("camera_4_library.mp4", zidane_img, bus_img),
    }

    registered: Dict[str, Dict] = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    for cid, (filename, primary, secondary) in scenarios.items():
        cam_dir = config.get_camera_video_dir(cid)
        cam_dir.mkdir(parents=True, exist_ok=True)
        out_path = cam_dir / filename

        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open VideoWriter for {out_path}")

        try:
            for idx in range(frames_per_video):
                frame = _compose_surveillance_frame(
                    base_img=primary,
                    frame_idx=idx,
                    total_frames=frames_per_video,
                    width=width,
                    height=height,
                    overlay_img=secondary,
                    camera_label=cid,
                )
                writer.write(frame)
        finally:
            writer.release()

        registered[cid] = register_camera_video(
            camera_id=cid,
            stored_path=out_path,
            source_mode="local",
            upload_status="Uploaded (Demo Sample)",
        )

    return registered


if __name__ == "__main__":
    info = generate_demo_videos()
    for cid, meta in info.items():
        print(f"{cid}: {meta['filename']} ({meta['resolution']}, {meta['duration_sec']}s)")
