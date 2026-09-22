# CrowdGuard AI — Real-Time Crowd Behavior Analysis & Early Hazard Prediction System

A production-grade AI-powered computer vision platform for real-time human detection, crowd density estimation, collective motion tracking, and early stampede hazard prediction.

---

## Key Features

- **High-Precision YOLOv8 Human Detection**: Optimized for dense crowds with strict aspect ratio and geometry filters to prevent double counting.
- **ByteTrack-Style IoU Tracking**: Multi-target association maintaining persistent track IDs and smooth trajectory paths across frames.
- **Gaussian Kernel Density Estimation (KDE)**: Spatial crowd density mapping with real-time color-coded density heatmaps.
- **Optical Flow & Motion Analysis**: Directional coherence tracking, running/panic surge classification, and collective velocity vector mapping.
- **Composite Hazard & Stampede Risk Engine**: Machine-learning backed (Isolation Forest + heuristic fusion) risk index (0–100%) with automated incident logging and CSV export.
- **Reference-Accurate Command Center Dashboard**: Built with FastAPI, WebSockets, HTML5, Tailwind CSS, and Chart.js featuring:
  - Live CCTV feed with telemetry overlays (CAM tag, live timestamps).
  - 4 Hero KPI cards (Total People Detected, Crowd Density, Risk Level, Crowd Movement).
  - Spline Density Trend chart with multi-level threshold legend (Low, Medium, High, Critical).
  - Real-time People Count bar chart.
  - Live Alert History log.
  - Multi-camera switcher (Main Entrance, Platform 2, East Gate, North Exit).
  - Anomaly snapshot gallery.
- **Multi-Source Video Ingestion**: Hot switching between physical webcams, synthetic demo streams, uploaded video files (MP4, AVI, MOV), and live RTSP network streams.

---

## Quick Start

### 1. Install Dependencies

Ensure Python 3.10+ is installed, then run:

```bash
pip install -r requirements.txt
```

### 2. Launch the Web Dashboard

```bash
python run_web.py
```

Once launched:
- **Local Browser**: [http://localhost:8000](http://localhost:8000)
- **Mobile / Local Network**: `http://<YOUR_LOCAL_IP>:8000`

### 3. Run Desktop GUI (OpenCV Mode)

```bash
# Default webcam
python main.py

# With a video file
python main.py --source path/to/video.mp4

# With an RTSP stream
python main.py --source rtsp://user:pass@host:port/stream
```

---

## Running the Automated Test Suite

All 50 unit, integration, and API test cases can be run with:

```bash
python -m pytest tests/ -v
```

---

## Database Architecture (SQLite / PostgreSQL)

CrowdGuard AI features an embedded high-concurrency database layer with **WAL mode (Write-Ahead Logging)** that stores:
- **Registered Cameras**: Station IDs, locations, stream sources, resolutions, and online status.
- **Incident Alerts**: Historical and real-time critical & warning events with timestamps and snapshot links.
- **Crowd Telemetry**: Time-series density, speed, running counts, and composite risk indices.
- **System Settings**: Persistent detection confidence, IoU thresholds, and alarm triggers.

### Database API Endpoints
- `GET /api/db/cameras` — List monitored camera feeds.
- `GET /api/db/alerts` — Retrieve logged safety alerts.
- `GET /api/db/telemetry` — Query time-series telemetry metrics.
- `GET /api/db/settings` — Query persistent system parameters.

---

## Cloud Deployment Guide

### Option 1: One-Click Deploy to Render
1. Push this repository to GitHub.
2. Sign in to [Render.com](https://render.com) and click **New > Blueprint**.
3. Connect your repository `tanay2906/Crowd-Detection-System`.
4. Render will automatically detect `render.yaml` and deploy the Dockerized web service.

### Option 2: Deploy with Docker / Docker Compose

```bash
# Build and launch with Docker Compose
docker compose up --build -d

# Check running status
docker compose ps
```

The service will be live on `http://localhost:8000`.

### Option 3: Deploy to Railway / Koyeb / Fly.io
This repository includes a production `Dockerfile` and `Procfile` configured for automated container builds and zero-downtime health checks.

---

## Project Structure

```
Crowd-Detection-System/
├── core/
│   ├── database.py          # SQLite/PostgreSQL database engine & schemas
│   ├── density.py           # Gaussian KDE crowd density estimator & heatmaps
│   ├── detector.py          # YOLOv8 human detector with crowd filtering
│   ├── hazard_predictor.py  # Isolation Forest anomaly engine & risk index
│   ├── motion.py            # Optical flow, velocity vectors, & panic surge
│   ├── tracker.py           # ByteTrack-style IoU tracker
│   └── video_capture.py     # Resilient multi-source video capture
├── static/
│   ├── css/style.css        # Command center dark theme styling
│   ├── js/dashboard.js      # WebSocket telemetry, charts & stream control
│   └── img/                 # High-resolution UI assets, thumbnails, skyline
├── templates/
│   └── index.html           # Full-stack command center dashboard
├── tests/
│   ├── test_detection.py    # Detection, tracking, and geometry tests
│   ├── test_hazard.py       # Density, motion, and hazard prediction tests
│   └── test_web.py          # FastAPI endpoints, WebSockets, & pipeline tests
├── utils/
│   ├── config.py            # CLI argument and settings parser
│   ├── geometry.py          # Bounding box IoU matrix computation
│   └── logger.py            # Structured terminal logging
├── main.py                  # OpenCV desktop application entry point
├── run_web.py               # Production web dashboard launcher
├── web_app.py               # FastAPI server, REST routes & WebSocket hubs
├── web_pipeline.py          # Multi-threaded streaming & inference manager
├── requirements.txt         # Project dependencies
└── README.md                # System documentation
```

---

## Author & Project Information

- **Project**: CrowdGuard AI — Real-Time Crowd Behavior Analysis & Early Hazard Prediction System
- **Developer**: Tanay Singh
- **Repository**: [https://github.com/tanay2906/Crowd-Detection-System.git](https://github.com/tanay2906/Crowd-Detection-System.git)
