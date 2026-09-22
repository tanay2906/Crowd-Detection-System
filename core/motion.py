"""
CrowdVision — Real-Time Crowd Motion & Velocity Analysis.

Extracts velocity vectors, speeds, directional coherence, and running/panic
patterns from tracked individuals to detect early stampede and crowd turbulence.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
import cv2
import numpy as np

from core.tracker import TrackedPerson


class CrowdMotionAnalyzer:
    """Extracts dynamic motion features and detects running / panic surges."""

    def __init__(
        self,
        running_speed_threshold: float = 16.0,
        walking_speed_threshold: float = 3.0,
    ) -> None:
        self.running_thresh = running_speed_threshold
        self.walking_thresh = walking_speed_threshold

    def analyze_tracks(
        self,
        tracks: List[TrackedPerson],
    ) -> dict:
        """Analyze velocities and flow patterns of all active tracks."""
        if not tracks:
            return {
                "mean_speed": 0.0,
                "max_speed": 0.0,
                "running_count": 0,
                "walking_count": 0,
                "stationary_count": 0,
                "directional_coherence": 1.0,
                "is_panic_running": False,
                "vectors": [],
            }

        speeds: List[float] = []
        angles: List[float] = []
        vectors: List[Dict[str, Any]] = []

        running_count = 0
        walking_count = 0
        stationary_count = 0

        for tp in tracks:
            pts = list(tp.trajectory)
            if len(pts) < 2:
                stationary_count += 1
                continue

            # Compute displacement over the last 3-5 frames for smooth velocity
            step = min(4, len(pts) - 1)
            p_prev = pts[-1 - step]
            p_curr = pts[-1]

            dx = p_curr[0] - p_prev[0]
            dy = p_curr[1] - p_prev[1]
            speed = math.sqrt(dx**2 + dy**2) / step

            speeds.append(speed)

            if speed > self.walking_thresh:
                angle = math.atan2(dy, dx)
                angles.append(angle)

            if speed >= self.running_thresh:
                state = "RUNNING"
                running_count += 1
            elif speed >= self.walking_thresh:
                state = "WALKING"
                walking_count += 1
            else:
                state = "STATIONARY"
                stationary_count += 1

            # Store vector for visual rendering
            if speed > 2.0:
                vectors.append(
                    {
                        "start": p_curr,
                        "end": (int(p_curr[0] + dx * 2.5), int(p_curr[1] + dy * 2.5)),
                        "speed": speed,
                        "state": state,
                    }
                )

        mean_speed = float(np.mean(speeds)) if speeds else 0.0
        max_speed = float(np.max(speeds)) if speeds else 0.0

        # Directional coherence (Rayleigh vector length)
        # 1.0 = all moving in identical direction; 0.0 = completely turbulent / scattered
        if len(angles) >= 2:
            cos_sum = sum(math.cos(a) for a in angles)
            sin_sum = sum(math.sin(a) for a in angles)
            r = math.sqrt(cos_sum**2 + sin_sum**2) / len(angles)
            coherence = float(r)
        else:
            coherence = 1.0

        # Panic condition: Multiple running individuals or extreme max speed
        is_panic = running_count >= 2 or (len(tracks) >= 3 and running_count / len(tracks) >= 0.4)

        return {
            "mean_speed": round(mean_speed, 2),
            "max_speed": round(max_speed, 2),
            "running_count": running_count,
            "walking_count": walking_count,
            "stationary_count": stationary_count,
            "directional_coherence": round(coherence, 2),
            "is_panic_running": is_panic,
            "vectors": vectors,
        }

    def render_motion_vectors(
        self,
        frame: np.ndarray,
        vectors: List[dict],
    ) -> np.ndarray:
        """Draw motion velocity arrows on the frame."""
        annotated = frame.copy()
        for vec in vectors:
            p1 = vec["start"]
            p2 = vec["end"]
            is_run = vec["state"] == "RUNNING"
            color = (0, 0, 255) if is_run else (0, 255, 255)
            thickness = 2 if is_run else 1
            cv2.arrowedLine(
                annotated,
                p1,
                p2,
                color,
                thickness,
                line_type=cv2.LINE_AA,
                tipLength=0.35,
            )
        return annotated
