"""
CrowdVision — Web Video & Inference Pipeline Manager.

Runs frame acquisition, YOLOv8 human detection, ByteTrack-style tracking,
spatial density estimation, motion/velocity analysis, and Isolation Forest
early hazard prediction in a background thread for real-time web delivery.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import deque
from typing import Any, Dict, Generator, List, Optional, Tuple

import cv2
import numpy as np

# Ensure crowdvision root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.density import CrowdDensityEstimator
from core.detector import Detection, HumanDetector
from core.hazard_predictor import HazardPredictor
from core.motion import CrowdMotionAnalyzer
from core.tracker import PersonTracker, TrackedPerson
from core.video_capture import VideoCapture
from core.database import db
from utils.logger import setup_logger

logger = setup_logger(__name__)

STATE_COLORS = {
    "tentative": (255, 150, 0),    # BGR blue-orange
    "confirmed": (0, 255, 0),      # green
    "lost":      (0, 255, 255),    # yellow
}


def draw_tracked_persons(
    frame: np.ndarray,
    tracks: List[TrackedPerson],
    show_trails: bool = True,
) -> np.ndarray:
    """Draw colour-coded boxes, ID labels, and trajectory trails."""
    annotated = frame.copy()

    for tp in tracks:
        color = STATE_COLORS.get(tp.state, (0, 255, 0))
        x1, y1, x2, y2 = tp.bbox

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # ID label with confidence
        label = f"ID: {tp.track_id} | {tp.confidence:.0%}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
        )
        label_y = max(y1, th + baseline + 4)
        cv2.rectangle(
            annotated,
            (x1, label_y - th - baseline - 4),
            (x1 + tw + 6, label_y),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 3, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Center indicator
        cv2.circle(annotated, tp.center, 4, (0, 0, 255), -1)

        # Trajectory trail
        if show_trails and len(tp.trajectory) >= 2:
            pts = list(tp.trajectory)
            for i in range(1, len(pts)):
                thickness = max(1, int(2 * (i / len(pts))))
                cv2.line(annotated, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    return annotated


def draw_hud(
    frame: np.ndarray,
    people_count: int,
    active_tracks: int,
    fps: float,
    inference_ms: float,
    hazard_level: str,
    hazard_score: int,
    density_level: str,
    paused: bool,
) -> np.ndarray:
    """Draw an aesthetic status bar at the top of the frame."""
    h, w = frame.shape[:2]
    hud_h = 40
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (15, 20, 30), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    level_color = (0, 255, 128) if hazard_level == "SAFE" else ((0, 200, 255) if hazard_level == "WARNING" else (0, 0, 255))
    cv2.line(frame, (0, hud_h), (w, hud_h), level_color, 2)

    status_text = (
        f"PEOPLE: {people_count} | DENSITY: {density_level} | "
        f"FPS: {fps:.1f} | INFER: {inference_ms:.1f}ms"
    )
    cv2.putText(
        frame,
        status_text,
        (14, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # Hazard Badge on top-right
    badge_text = f"RISK: {hazard_score}% [{hazard_level}]"
    (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    bx = w - tw - 16
    cv2.putText(
        frame,
        badge_text,
        (bx, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        level_color,
        2,
        cv2.LINE_AA,
    )

    return frame


class WebPipelineManager:
    """Manages acquisition, YOLOv8 inference, density, motion, and hazard analytics."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        default_source: int | str = 0,
        confidence: float = 0.5,
        iou_threshold: float = 0.3,
        max_age: int = 30,
        min_hits: int = 3,
        screenshot_dir: str = "screenshots",
    ) -> None:
        self.model_path = model_path
        self.source = default_source
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.min_hits = min_hits
        self.screenshot_dir = screenshot_dir

        os.makedirs(self.screenshot_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._running = False
        self._paused = False
        self._thread: Optional[threading.Thread] = None

        # View option toggles
        self.show_heatmap = False
        self.show_motion_vectors = True
        self.show_boxes = True

        # Core CV & AI Components
        self.detector = HumanDetector(model_path=model_path, confidence=confidence)
        self.tracker = PersonTracker(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold,
        )
        self.density_estimator = CrowdDensityEstimator()
        self.motion_analyzer = CrowdMotionAnalyzer()
        self.hazard_predictor = HazardPredictor()

        self.cap: Optional[VideoCapture] = None

        # Shared frame buffers
        self._latest_annotated_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._frame_cond = threading.Condition(self._lock)

        # Telemetry container
        self.telemetry: Dict[str, Any] = {
            "people_count": 0,
            "active_tracks": 0,
            "total_ids": 0,
            "fps": 0.0,
            "inference_ms": 0.0,
            "source": str(default_source),
            "paused": False,
            "confidence": confidence,
            "iou_threshold": iou_threshold,
            "is_camera_open": False,
            "status_message": "Initializing...",
            "history": [],
            # New Hazard & Behavior Fields
            "hazard_score": 0,
            "hazard_level": "SAFE",
            "level_color": "#10b981",
            "status_description": "Normal: Safe crowd conditions",
            "density_level": "LOW",
            "peak_density": 0.0,
            "mean_speed": 0.0,
            "max_speed": 0.0,
            "running_count": 0,
            "is_panic_running": False,
            "active_events": [],
            "recent_incidents": [],
            "total_incidents": 0,
            "view_options": {
                "show_heatmap": self.show_heatmap,
                "show_motion_vectors": self.show_motion_vectors,
                "show_boxes": self.show_boxes,
            },
        }
        self._history_queue: deque = deque(maxlen=30)
        self._is_demo_mode = False
        self._demo_tick = 0

    def start(self) -> None:
        """Start the background processing thread."""
        if self._running:
            return
        self._running = True
        self._open_source(self.source)
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()
        logger.info("WebPipelineManager worker loop started.")

    def stop(self) -> None:
        """Stop worker and release camera resources."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
            self.cap = None
        logger.info("WebPipelineManager stopped.")

    def _open_source(self, src: int | str) -> None:
        """Attempt to open camera/stream source or fallback to demo generator."""
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        self._is_demo_mode = False

        if str(src).lower() == "demo":
            self._is_demo_mode = True
            logger.info("Switched to Synthetic Demo Mode.")
            with self._lock:
                self.telemetry["source"] = "Synthetic Demo Simulation"
                self.telemetry["is_camera_open"] = True
                self.telemetry["status_message"] = "Running synthetic crowd simulation"
            return

        try:
            parsed_src: int | str = src
            if isinstance(src, str) and src.isdigit():
                parsed_src = int(src)

            cap = VideoCapture(parsed_src)
            success = cap.start()
            if success:
                self.cap = cap
                with self._lock:
                    self.telemetry["source"] = str(parsed_src)
                    self.telemetry["is_camera_open"] = True
                    self.telemetry["status_message"] = f"Connected to {parsed_src}"
                logger.info("Successfully opened video source: %s", parsed_src)
                return
        except Exception as err:
            logger.warning("Failed to open source %s (%s). Falling back to Demo mode.", src, err)

        self._is_demo_mode = True
        with self._lock:
            self.telemetry["source"] = f"{src} (Unavailable - Demo Mode)"
            self.telemetry["is_camera_open"] = False
            self.telemetry["status_message"] = "Camera unavailable. Running simulated stream."

    def _generate_demo_frame(self) -> np.ndarray:
        """Generate simulated crowd frames with walking and panic scenarios."""
        self._demo_tick += 1
        t = self._demo_tick * 0.05
        h, w = 480, 640
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Subtle dark surveillance grid
        for y in range(0, h, 40):
            cv2.line(frame, (0, y), (w, y), (20, 24, 32), 1)
        for x in range(0, w, 40):
            cv2.line(frame, (x, 0), (x, h), (20, 24, 32), 1)

        # Simulation cycle: 15 seconds calm walking, followed by 10 seconds crowd rush
        cycle = (self._demo_tick // 30) % 25
        is_surge_phase = cycle >= 15

        targets = []
        if not is_surge_phase:
            # Calm walking (2 people)
            p1_x = int(w * 0.35 + np.sin(t * 0.6) * 110)
            p1_y = int(h * 0.45)
            p2_x = int(w * 0.65 - np.cos(t * 0.5) * 90)
            p2_y = int(h * 0.52 + np.sin(t * 0.4) * 30)
            targets = [(p1_x, p1_y, "Walking", (160, 160, 160)), (p2_x, p2_y, "Walking", (160, 160, 160))]
        else:
            # Crowd Surge / Rapid Panic Rush (5 people running)
            rush_offset = ((self._demo_tick * 8) % 700) - 50
            for i, (base_y, tag) in enumerate([(180, "Running"), (230, "Fast Walk"), (280, "Running"), (330, "Rush"), (380, "Running")]):
                px = (rush_offset + i * 50) % 640
                py = base_y
                color = (120, 120, 240) if "Run" in tag else (180, 180, 180)
                targets.append((px, py, tag, color))

        for px, py, name, col in targets:
            bw, bh = 65, 140
            x1, y1 = px - bw // 2, py - bh // 2
            x2, y2 = x1 + bw, y1 + bh
            cv2.circle(frame, (px, y1 + 20), 16, col, -1)
            cv2.rectangle(frame, (x1 + 8, y1 + 38), (x2 - 8, y2), col, -1)
            cv2.putText(
                frame,
                name,
                (x1 + 4, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (200, 200, 200),
                1,
            )

        demo_label = "SYNTHETIC CROWD SIMULATION — " + ("PANIC SURGE TEST" if is_surge_phase else "NORMAL WALKING")
        cv2.putText(
            frame,
            demo_label,
            (w // 2 - 200, h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 180, 255) if is_surge_phase else (120, 120, 120),
            1,
            cv2.LINE_AA,
        )
        return frame

    def _worker_loop(self) -> None:
        """Core frame acquisition and AI hazard analysis loop."""
        prev_time = time.perf_counter()
        fps = 0.0

        while self._running:
            if self._paused:
                time.sleep(0.05)
                continue

            frame: Optional[np.ndarray] = None

            if self._is_demo_mode or self.cap is None:
                frame = self._generate_demo_frame()
                time.sleep(0.033)
            else:
                ret, raw = self.cap.read()
                if not ret or raw is None:
                    if isinstance(self.source, str) and os.path.isfile(self.source):
                        self._open_source(self.source)
                        continue
                    time.sleep(0.02)
                    continue
                frame = raw

            # 1. Detection
            t0 = time.perf_counter()
            detections = self.detector.detect(frame)
            inference_ms = self.detector.get_inference_time()

            # 2. Tracking
            tracks = self.tracker.update(detections)

            # 3. Density & Heatmap Analysis
            centers = [d.center for d in detections]
            density_map = self.density_estimator.compute_density_map(frame.shape, centers)
            density_info = self.density_estimator.analyze_density(density_map, len(detections))

            # 4. Motion & Velocity Analysis
            motion_info = self.motion_analyzer.analyze_tracks(tracks)

            # 5. Early Hazard Prediction (Isolation Forest + Risk Index)
            hazard_info = self.hazard_predictor.evaluate_hazard(
                num_people=len(detections),
                density_info=density_info,
                motion_info=motion_info,
            )

            # 6. FPS Calculation
            t1 = time.perf_counter()
            dt = t1 - prev_time
            prev_time = t1
            fps = 0.9 * fps + 0.1 * (1.0 / dt if dt > 0 else 30.0)

            # 7. Render Visual Overlays
            annotated = frame.copy()

            # Optional: Density Heatmap Overlay
            if self.show_heatmap:
                annotated = self.density_estimator.render_heatmap_overlay(
                    annotated, density_map, alpha=0.55
                )

            # Optional: Motion Flow Vectors
            if self.show_motion_vectors and motion_info.get("vectors"):
                annotated = self.motion_analyzer.render_motion_vectors(
                    annotated, motion_info["vectors"]
                )

            # Optional: Tracking Bounding Boxes & IDs
            if self.show_boxes:
                annotated = draw_tracked_persons(annotated, tracks, show_trails=True)

            # Heads-Up Display
            annotated = draw_hud(
                annotated,
                people_count=len(detections),
                active_tracks=len(tracks),
                fps=fps,
                inference_ms=inference_ms,
                hazard_level=hazard_info["hazard_level"],
                hazard_score=hazard_info["hazard_score"],
                density_level=density_info["density_level"],
                paused=self._paused,
            )

            # 8. Encode frame to JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            ret, jpeg_buffer = cv2.imencode(".jpg", annotated, encode_param)
            jpeg_bytes = jpeg_buffer.tobytes() if ret else None

            # 9. Periodic Telemetry Update
            now_str = time.strftime("%H:%M:%S")
            if not self._history_queue or (time.time() - getattr(self, "_last_hist_t", 0)) >= 1.0:
                self._history_queue.append(
                    {
                        "time": now_str,
                        "count": len(detections),
                        "risk": hazard_info["hazard_score"],
                    }
                )
                self._last_hist_t = time.time()

                # Periodic database telemetry logging (every ~10 seconds)
                if not hasattr(self, "_last_db_t") or (time.time() - self._last_db_t) >= 10.0:
                    self._last_db_t = time.time()
                    try:
                        db.log_telemetry(
                            camera_name=str(self.current_source_name),
                            count=len(detections),
                            density_level=density_info["density_level"],
                            peak_density=density_info["peak_density"],
                            risk=hazard_info["hazard_score"],
                            hazard_level=hazard_info["hazard_level"],
                            speed=motion_info["mean_speed"],
                            running=motion_info["running_count"],
                        )
                        if hazard_info["hazard_level"] in ("WARNING", "CRITICAL"):
                            db.add_alert(
                                camera_name=str(self.current_source_name),
                                alert_type=density_info["density_level"],
                                severity=hazard_info["hazard_level"],
                                message=hazard_info["status_description"],
                                people_count=len(detections),
                                density_level=density_info["density_level"],
                                risk_score=hazard_info["hazard_score"],
                            )
                    except Exception as e:
                        logger.debug("DB log error: %s", e)

            # Store state safely
            with self._lock:
                self._latest_annotated_frame = annotated
                self._latest_jpeg = jpeg_bytes
                self.telemetry.update(
                    {
                        "people_count": len(detections),
                        "active_tracks": len(tracks),
                        "total_ids": self.tracker.total_ids_assigned,
                        "fps": round(fps, 1),
                        "inference_ms": round(inference_ms, 1),
                        "paused": self._paused,
                        "confidence": self.detector.confidence,
                        "iou_threshold": self.tracker.iou_threshold,
                        "history": list(self._history_queue),
                        # Hazard Analytics
                        "hazard_score": hazard_info["hazard_score"],
                        "hazard_level": hazard_info["hazard_level"],
                        "level_color": hazard_info["level_color"],
                        "status_description": hazard_info["status_description"],
                        "density_level": density_info["density_level"],
                        "peak_density": density_info["peak_density"],
                        "mean_speed": motion_info["mean_speed"],
                        "max_speed": motion_info["max_speed"],
                        "running_count": motion_info["running_count"],
                        "is_panic_running": motion_info["is_panic_running"],
                        "active_events": hazard_info["active_events"],
                        "recent_incidents": hazard_info["recent_incidents"],
                        "total_incidents": hazard_info["total_incidents"],
                        "view_options": {
                            "show_heatmap": self.show_heatmap,
                            "show_motion_vectors": self.show_motion_vectors,
                            "show_boxes": self.show_boxes,
                        },
                    }
                )
                self._frame_cond.notify_all()

    def set_view_options(
        self,
        show_heatmap: Optional[bool] = None,
        show_motion_vectors: Optional[bool] = None,
        show_boxes: Optional[bool] = None,
    ) -> Dict[str, bool]:
        """Update active overlay visualization toggles."""
        with self._lock:
            if show_heatmap is not None:
                self.show_heatmap = show_heatmap
            if show_motion_vectors is not None:
                self.show_motion_vectors = show_motion_vectors
            if show_boxes is not None:
                self.show_boxes = show_boxes
            return {
                "show_heatmap": self.show_heatmap,
                "show_motion_vectors": self.show_motion_vectors,
                "show_boxes": self.show_boxes,
            }

    def generate_mjpeg_stream(self) -> Generator[bytes, None, None]:
        """Generator yielding multipart MJPEG chunks for FastAPI StreamingResponse."""
        while self._running:
            with self._frame_cond:
                self._frame_cond.wait(timeout=0.2)
                frame_data = self._latest_jpeg

            if frame_data is not None:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_data + b"\r\n"
                )
            else:
                time.sleep(0.03)

    def switch_source(self, new_source: int | str) -> Dict[str, Any]:
        """Switch video capture source dynamically."""
        logger.info("Switching video source to: %s", new_source)
        with self._lock:
            self.source = new_source
            self.tracker.reset()
        self._open_source(new_source)
        return {"status": "ok", "source": str(self.telemetry["source"])}

    def set_confidence(self, conf: float) -> float:
        """Update detection confidence threshold."""
        conf = max(0.05, min(0.99, conf))
        self.confidence = conf
        self.detector.confidence = conf
        with self._lock:
            self.telemetry["confidence"] = conf
        return conf

    def set_iou_threshold(self, iou: float) -> float:
        """Update tracker IoU threshold."""
        iou = max(0.05, min(0.95, iou))
        self.iou_threshold = iou
        self.tracker.iou_threshold = iou
        with self._lock:
            self.telemetry["iou_threshold"] = iou
        return iou

    def toggle_pause(self) -> bool:
        """Toggle pause/play state."""
        self._paused = not self._paused
        with self._lock:
            self.telemetry["paused"] = self._paused
        return self._paused

    def reset_tracker(self) -> None:
        """Reset all active tracks and ID counters."""
        self.tracker.reset()
        with self._lock:
            self.telemetry["active_tracks"] = 0
            self.telemetry["total_ids"] = 0

    def take_screenshot(self) -> Optional[str]:
        """Capture and save current annotated frame."""
        with self._lock:
            frame = (
                self._latest_annotated_frame.copy()
                if self._latest_annotated_frame is not None
                else None
            )

        if frame is None:
            return None

        filename = f"hazard_capture_{int(time.time() * 1000)}.png"
        filepath = os.path.join(self.screenshot_dir, filename)
        cv2.imwrite(filepath, frame)
        logger.info("Saved snapshot → %s", filepath)
        return filename

    def get_telemetry(self) -> Dict[str, Any]:
        """Return a copy of the current telemetry dict."""
        with self._lock:
            return dict(self.telemetry)
