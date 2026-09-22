#!/usr/bin/env python3
"""
CrowdVision — Real-time Human Detection & Tracking System.

Entry point: parses CLI arguments, runs the
Frame → Detect → Track → Visualize → Display pipeline.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

import cv2
import numpy as np

# Ensure the project root is on sys.path so relative imports work when
# invoked as ``python main.py`` from inside the crowdvision/ directory.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.detector import HumanDetector
from core.tracker import PersonTracker, TrackedPerson
from core.video_capture import VideoCapture
from utils.config import Config
from utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Colour palette per track state ──────────────────────────────

STATE_COLORS = {
    "tentative": (255, 150, 0),    # blue-ish (BGR)
    "confirmed": (0, 255, 0),      # green
    "lost":      (0, 255, 255),    # yellow
}


# ── CLI ─────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="CrowdVision",
        description="Real-time human detection & tracking using YOLOv8 + IoU tracker.",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index, file path, or RTSP URL (default: 0)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--display",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the video window (default: True)",
    )
    parser.add_argument(
        "--save-output",
        type=str,
        default=None,
        help="Path to save the processed video (e.g. output.mp4)",
    )
    parser.add_argument(
        "--skip-frames",
        type=int,
        default=1,
        help="Process every Nth frame (default: 1 = every frame)",
    )
    # Tracker arguments
    parser.add_argument(
        "--max-age",
        type=int,
        default=30,
        help="Frames before a lost track is deleted (default: 30)",
    )
    parser.add_argument(
        "--min-hits",
        type=int,
        default=3,
        help="Consecutive detections to confirm a track (default: 3)",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.3,
        help="Minimum IoU for track↔detection matching (default: 0.3)",
    )
    return parser.parse_args()


# ── Drawing helpers ─────────────────────────────────────────────


def draw_tracked_persons(
    frame: np.ndarray,
    tracks: List[TrackedPerson],
) -> np.ndarray:
    """Draw colour-coded boxes, ID labels, and trajectory trails."""
    annotated = frame.copy()

    for tp in tracks:
        color = STATE_COLORS.get(tp.state, (0, 255, 0))
        x1, y1, x2, y2 = tp.bbox

        # Bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # ID label
        label = f"ID: {tp.track_id}  {tp.confidence:.0%}"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
        )
        cv2.rectangle(
            annotated,
            (x1, y1 - th - baseline - 4),
            (x1 + tw, y1),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

        # Center dot
        cv2.circle(annotated, tp.center, 4, (0, 0, 255), -1)

        # Trajectory trail
        if len(tp.trajectory) >= 2:
            pts = list(tp.trajectory)
            for i in range(1, len(pts)):
                # Fade older points: thinner + more transparent
                thickness = max(1, int(2 * (i / len(pts))))
                cv2.line(annotated, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

    return annotated


def draw_overlay(
    frame: np.ndarray,
    people_count: int,
    active_tracks: int,
    total_ids: int,
    fps: float,
    inference_ms: float,
    source_label: str,
    confidence: float,
    paused: bool,
) -> np.ndarray:
    """Draw an information overlay on the top-left of *frame* (in-place)."""
    lines = [
        f"People Detected: {people_count}",
        f"Active Tracks: {active_tracks}",
        f"Total IDs Assigned: {total_ids}",
        f"FPS: {fps:.1f}  |  Inference: {inference_ms:.1f} ms",
        f"Source: {source_label}  |  Conf: {confidence:.0%}",
    ]
    if paused:
        lines.append("** PAUSED **")

    pad = 10
    line_h = 22
    box_w = 380
    box_h = pad * 2 + line_h * len(lines)

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Border
    cv2.rectangle(frame, (10, 10), (10 + box_w, 10 + box_h), (0, 255, 0), 1)

    for i, line in enumerate(lines):
        y = 10 + pad + line_h * (i + 1) - 4
        cv2.putText(
            frame, line, (20, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA,
        )
    return frame


# ── Main loop ───────────────────────────────────────────────────


def main() -> None:
    args = parse_args()
    config = Config.from_args(args)

    # Source label for overlay
    source_label = str(config.source)
    if isinstance(config.source, int):
        source_label = f"webcam:{config.source}"

    # Initialise components
    cap = VideoCapture(config.source)
    try:
        cap.start()
    except ValueError as exc:
        logger.error(str(exc))
        sys.exit(1)

    detector = HumanDetector(
        model_path=config.model_path,
        confidence=config.confidence,
        device=config.device,
    )

    tracker = PersonTracker(
        max_age=config.max_age,
        min_hits=config.min_hits,
        iou_threshold=config.iou_threshold,
        trajectory_length=config.trajectory_length,
    )

    props = cap.get_properties()
    logger.info("Video properties: %s", props)

    # Video writer (optional)
    writer: cv2.VideoWriter | None = None
    if config.save_output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            config.save_output,
            fourcc,
            props["fps"] if props["fps"] > 0 else 25.0,
            (props["width"], props["height"]),
        )
        logger.info("Saving output to '%s'", config.save_output)

    # Screenshot directory
    os.makedirs(config.screenshot_dir, exist_ok=True)

    # State
    paused = False
    frame_idx = 0
    fps = 0.0
    prev_time = time.perf_counter()

    logger.info("Starting CrowdVision — press 'q' to quit.")

    try:
        while True:
            # ── Handle pause ────────────────────────────────────
            if paused:
                key = cv2.waitKey(100) & 0xFF
                if key == ord("p"):
                    paused = False
                    logger.info("Resumed.")
                elif key == ord("q"):
                    break
                continue

            # ── Read frame ──────────────────────────────────────
            ret, frame = cap.read()
            if not ret:
                if not isinstance(config.source, int):
                    logger.info("End of video stream.")
                    break
                continue

            frame_idx += 1

            # ── Skip frames ────────────────────────────────────
            if config.skip_frames > 1 and frame_idx % config.skip_frames != 0:
                continue

            # ── Detect ──────────────────────────────────────────
            detections = detector.detect(frame)
            inference_ms = detector.get_inference_time()

            # ── Track ───────────────────────────────────────────
            tracks = tracker.update(detections)

            # ── Annotate ────────────────────────────────────────
            annotated = draw_tracked_persons(frame, tracks)

            # ── FPS calculation ─────────────────────────────────
            now = time.perf_counter()
            dt = now - prev_time
            fps = 1.0 / dt if dt > 0 else 0.0
            prev_time = now

            # ── Overlay ────────────────────────────────────────
            annotated = draw_overlay(
                annotated,
                people_count=len(detections),
                active_tracks=len(tracks),
                total_ids=tracker.total_ids_assigned,
                fps=fps,
                inference_ms=inference_ms,
                source_label=source_label,
                confidence=detector.confidence,
                paused=paused,
            )

            # ── Save frame to output video ─────────────────────
            if writer is not None:
                writer.write(annotated)

            # ── Display ────────────────────────────────────────
            if config.display:
                cv2.imshow(config.window_name, annotated)

            # Log periodically
            if frame_idx % 60 == 0:
                logger.info(
                    "Frame %d — %d active tracks (%d total IDs) | FPS %.1f | Inference %.1f ms",
                    frame_idx,
                    len(tracks),
                    tracker.total_ids_assigned,
                    fps,
                    inference_ms,
                )

            # ── Keyboard controls ──────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                logger.info("Quit requested.")
                break
            elif key == ord("s"):
                fname = os.path.join(
                    config.screenshot_dir, f"screenshot_{frame_idx}.png"
                )
                cv2.imwrite(fname, annotated)
                logger.info("Screenshot saved → %s", fname)
            elif key == ord("p"):
                paused = True
                logger.info("Paused. Press 'p' again to resume.")
            elif key == ord("+") or key == ord("="):
                detector.confidence = min(
                    config.confidence_max,
                    round(detector.confidence + config.confidence_step, 2),
                )
                logger.info("Confidence ↑ %.0f%%", detector.confidence * 100)
            elif key == ord("-") or key == ord("_"):
                detector.confidence = max(
                    config.confidence_min,
                    round(detector.confidence - config.confidence_step, 2),
                )
                logger.info("Confidence ↓ %.0f%%", detector.confidence * 100)
            elif key == ord("r"):
                tracker.reset()
                logger.info("Tracker reset.")

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        logger.info("CrowdVision shut down cleanly.")


if __name__ == "__main__":
    main()
