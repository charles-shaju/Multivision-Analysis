
# MultiVision – A Distributed Multi-Camera Video Analysis System Using Parallel Computing

MultiVision is an end-to-end multi-camera video surveillance and parallel computing application built with **Python 3.12**, **OpenCV**, **Ultralytics YOLO11n**, **Python Multiprocessing**, **Flask**, **Streamlit**, **Plotly**, **PyArrow**, **NumPy**, and **Psutil**.

It models a centralized processing node that receives recorded video feeds from four distributed camera sources (`Camera_1` – College Entrance, `Camera_2` – College Corridor, `Camera_3` – Parking Area, `Camera_4` – Library) over a local Wi-Fi/LAN network, performs YOLO11n object detection for people and vehicles, evaluates crowd density alerts, and quantitatively benchmarks **Sequential** versus **Parallel (Multiprocessing)** execution.

## Project Objectives

1. Distributed video ingestion using Flask.
2. Detect people and vehicles using YOLO11n.
3. Compare sequential and multiprocessing execution.
4. Generate crowd density alerts.
5. Evaluate execution time, FPS, CPU utilization, memory usage, speedup, and parallel efficiency.
6. Display results through an interactive Streamlit dashboard.

## Technologies Used

- Python 3.12
- OpenCV
- YOLO11n / Ultralytics
- Python Multiprocessing
- Flask
- Streamlit
- Plotly
- NumPy
- PyArrow
- Psutil

## System Architecture

Four camera sources send video feeds to a centralized Flask server. The processing engine performs sequential or parallel object detection. The results are passed to analytics and performance modules and displayed on the Streamlit dashboard.

## Project Structure

```text
multivision_analysis/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── source/
├── server/
├── detection/
├── parallel/
├── analytics/
├── performance/
├── dashboard/
├── videos/
├── results/
├── models/
├── output/
└── tests/
```

## Performance Evaluation

The system compares sequential and parallel processing using:

- Execution Time
- Aggregate FPS
- CPU Utilization
- Memory Usage
- Speedup
- Parallel Efficiency

**Speedup:**

Speedup = Sequential Execution Time / Parallel Execution Time

**Parallel Efficiency:**

Efficiency = (Speedup / Number of Workers) × 100

## Live Webcam Streams

The **Live Cameras** page can connect to RTSP feeds and run YOLO inference concurrently. A separate RTSP server (for example, MediaMTX) must be running on the MultiVision host and reachable by all camera computers. For remote demo machines, Tailscale can provide network connectivity; each Windows client publishes its webcam to a distinct path.

1. Download and start [MediaMTX](https://mediamtx.org/docs/kickoff/install) on the computer running MultiVision. Its default RTSP port is `8554`.
2. On each Windows camera computer, install FFmpeg, then list webcam names:

   ```powershell
   ffmpeg -list_devices true -f dshow -i dummy
   ```

3. Copy `source/publish_webcam.ps1` to each client and publish the webcam using the RTSP server's reachable IP or host name. Python is not required on the clients:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\source\publish_webcam.ps1 -CameraId Camera_1 -ServerHost 100.x.y.z -WebcamName "Integrated Camera"
   ```

   Use `Camera_1` through `Camera_4` on the four clients and replace `100.x.y.z` with the MultiVision host's address. Use the exact webcam name reported by FFmpeg.
4. On the MultiVision dashboard, open **Live Cameras**, check the four RTSP URLs (`camera1` through `camera4`), choose the confidence/device/frame-stride settings, and click **Connect and start live processing**.

Each camera has its own capture and inference worker. The capture side keeps only the newest frame, so slow inference skips stale frames instead of accumulating a growing delay. The host needs enough CPU/GPU memory to run one YOLO model per active camera. Increase frame stride or lower webcam resolution/frame rate if the host cannot keep up.

## Running the Project

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Launch the dashboard:

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Team Collaboration

The project covers video source management, network communication, parallel processing, object detection, alert analytics, dashboard development, and performance evaluation.
