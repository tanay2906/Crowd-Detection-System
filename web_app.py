"""
CrowdVision — FastAPI Web Server & API Layer.

Exposes REST APIs, WebSocket telemetry, incident logging, and live MJPEG video
streaming for the Real-Time AI-Based Crowd Behavior Analysis & Early Hazard Prediction System.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

# Add crowdvision root to path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from web_pipeline import WebPipelineManager
from core.database import db
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Directories
STATIC_DIR = os.path.join(BASE_DIR, "static")
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
SCREENSHOTS_DIR = os.path.join(BASE_DIR, "screenshots")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(TEMPLATES_DIR, exist_ok=True)
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(SCREENSHOTS_DIR, exist_ok=True)

# Global pipeline instance
pipeline = WebPipelineManager(
    model_path=os.path.join(BASE_DIR, "yolov8n.pt"),
    default_source=0,
    confidence=0.5,
    screenshot_dir=SCREENSHOTS_DIR,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start pipeline on app startup and stop on shutdown."""
    logger.info("Initializing Crowd Hazard Prediction pipeline...")
    pipeline.start()
    yield
    logger.info("Stopping Crowd Hazard Prediction pipeline...")
    pipeline.stop()


app = FastAPI(
    title="Real-Time AI-Based Crowd Behavior Analysis & Early Hazard Prediction System",
    description="United College of Engineering & Research, Prayagraj - Final Year Project Platform",
    version="2.0.0",
    lifespan=lifespan,
)

# Mount statics and templates
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/screenshots", StaticFiles(directory=SCREENSHOTS_DIR), name="screenshots")
templates = Jinja2Templates(directory=TEMPLATES_DIR)


# ── Pydantic Request Models ──────────────────────────────────────

class SettingsRequest(BaseModel):
    confidence: Optional[float] = None
    iou_threshold: Optional[float] = None


class ViewOptionsRequest(BaseModel):
    show_heatmap: Optional[bool] = None
    show_motion_vectors: Optional[bool] = None
    show_boxes: Optional[bool] = None


class SourceRequest(BaseModel):
    source: Any


# ── Frontend Views ───────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index_view(request: Request):
    """Render the dashboard UI."""
    return templates.TemplateResponse(request=request, name="index.html")


# ── Video Streaming ──────────────────────────────────────────────

@app.get("/video_feed")
def video_feed():
    """MJPEG stream endpoint for real-time video playback in HTML."""
    return StreamingResponse(
        pipeline.generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ── REST API ─────────────────────────────────────────────────────

@app.get("/api/stats")
def get_stats() -> Dict[str, Any]:
    """Fetch current system telemetry (counts, FPS, hazard score, density)."""
    return pipeline.get_telemetry()


@app.post("/api/settings")
def update_settings(payload: SettingsRequest) -> Dict[str, Any]:
    """Update detection confidence and IoU tracking parameters."""
    res = {}
    if payload.confidence is not None:
        res["confidence"] = pipeline.set_confidence(payload.confidence)
    if payload.iou_threshold is not None:
        res["iou_threshold"] = pipeline.set_iou_threshold(payload.iou_threshold)
    return {"status": "ok", "settings": res}


@app.post("/api/view_options")
def update_view_options(payload: ViewOptionsRequest) -> Dict[str, Any]:
    """Toggle heatmap overlay, motion vectors, and bounding boxes."""
    opts = pipeline.set_view_options(
        show_heatmap=payload.show_heatmap,
        show_motion_vectors=payload.show_motion_vectors,
        show_boxes=payload.show_boxes,
    )
    return {"status": "ok", "view_options": opts}


@app.post("/api/source")
def switch_source(payload: SourceRequest) -> Dict[str, Any]:
    """Switch active video capture device / file / stream."""
    src = payload.source
    return pipeline.switch_source(src)


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload a video file and set it as the active stream source."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    allowed_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format '{ext}'. Allowed: {', '.join(allowed_exts)}",
        )

    dest_path = os.path.join(UPLOADS_DIR, f"uploaded_{file.filename}")
    with open(dest_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Switch pipeline source to uploaded video
    pipeline.switch_source(dest_path)
    logger.info("Uploaded video switched to: %s", dest_path)
    return {"status": "ok", "source": file.filename, "filepath": dest_path}


@app.post("/api/action/pause")
def action_pause() -> Dict[str, Any]:
    """Toggle pause / resume on the live stream."""
    is_paused = pipeline.toggle_pause()
    return {"status": "ok", "paused": is_paused}


@app.post("/api/action/reset_tracker")
def action_reset_tracker() -> Dict[str, Any]:
    """Reset tracked objects and cumulative IDs."""
    pipeline.reset_tracker()
    return {"status": "ok", "message": "Tracker reset"}


@app.post("/api/action/screenshot")
def action_screenshot() -> Dict[str, Any]:
    """Capture snapshot of the current annotated frame."""
    fname = pipeline.take_screenshot()
    if not fname:
        raise HTTPException(status_code=500, detail="Could not capture frame")
    return {"status": "ok", "filename": fname, "url": f"/screenshots/{fname}"}


@app.get("/api/screenshots")
def list_screenshots() -> Dict[str, Any]:
    """List all captured screenshots sorted by newest first."""
    files = []
    if os.path.exists(SCREENSHOTS_DIR):
        for f in os.listdir(SCREENSHOTS_DIR):
            if f.lower().endswith((".png", ".jpg", ".jpeg")):
                files.append(f)
    files.sort(
        key=lambda x: os.path.getmtime(os.path.join(SCREENSHOTS_DIR, x)),
        reverse=True,
    )
    return {"screenshots": files}


# ── Hazard Alert Incidents & Reporting ───────────────────────────

@app.get("/api/alerts")
def get_alerts() -> Dict[str, Any]:
    """Get all logged hazard incidents."""
    incidents = pipeline.hazard_predictor.get_all_incidents()
    return {"incidents": incidents, "count": len(incidents)}


@app.post("/api/alerts/clear")
def clear_alerts() -> Dict[str, Any]:
    """Clear logged hazard incidents."""
    pipeline.hazard_predictor.clear_incidents()
    return {"status": "ok", "message": "Alerts cleared"}


@app.get("/api/alerts/export")
def export_alerts_csv():
    """Download CSV audit report of all logged hazard events."""
    csv_data = pipeline.hazard_predictor.generate_csv_report()
    return Response(
        content=csv_data,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=hazard_incident_report.csv"},
    )


# ── Database Operations & Query APIs ─────────────────────────────

@app.get("/api/db/cameras")
def get_db_cameras():
    """Retrieve all monitored camera stations from SQLite database."""
    return {"cameras": db.get_cameras()}


@app.get("/api/db/alerts")
def get_db_alerts(limit: int = 20):
    """Retrieve security and crowd hazard alert logs from SQLite database."""
    return {"alerts": db.get_recent_alerts(limit=limit)}


@app.get("/api/db/telemetry")
def get_db_telemetry(limit: int = 50, camera_name: Optional[str] = None):
    """Retrieve time-series density and hazard metrics from SQLite database."""
    return {"telemetry": db.get_recent_telemetry(camera_name=camera_name, limit=limit)}


@app.get("/api/db/settings")
def get_db_settings():
    """Retrieve persistent system thresholds and vision options."""
    return {"settings": db.get_settings()}


# ── WebSocket Telemetry ──────────────────────────────────────────

@app.websocket("/ws/stats")
async def websocket_telemetry(websocket: WebSocket):
    """Low-latency WebSocket pushing telemetry to client every 150ms."""
    await websocket.accept()
    try:
        while True:
            data = pipeline.get_telemetry()
            await websocket.send_json(data)
            await asyncio.sleep(0.15)
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.debug("WebSocket telemetry closed: %s", exc)
