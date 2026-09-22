"""
CrowdVision — Early Hazard Prediction & Anomaly Detection System.

Implements Isolation Forest anomaly detection and composite Stampede/Hazard
Risk scoring as specified in the Final Year Project Methodology (Slide 6 & 7).
"""

from __future__ import annotations

import csv
import io
import time
from collections import deque
from typing import Any, Dict, List, Optional
import numpy as np
from sklearn.ensemble import IsolationForest

from utils.logger import setup_logger

logger = setup_logger(__name__)


class HazardPredictor:
    """Predicts early crowd hazards, stampede risks, and abnormal behavior."""

    def __init__(self) -> None:
        self.history_len = 30
        self.count_history: deque = deque(maxlen=self.history_len)
        self.incidents: List[Dict[str, Any]] = []

        # Isolation Forest for abnormal behavior
        self.iso_forest = IsolationForest(
            n_estimators=50,
            contamination=0.08,
            random_state=42,
        )
        self._init_anomaly_model()

        self._last_alert_time: float = 0.0
        self._alert_cooldown: float = 4.0  # seconds between duplicate logged alerts

    def _init_anomaly_model(self) -> None:
        """Seed Isolation Forest with simulated baseline normal crowd distributions."""
        np.random.seed(42)
        # Normal features: [num_people, density_risk, mean_speed, max_speed, running_ratio]
        # Normal crowd: 1-8 people, density_risk 0.1-0.4, speed 2-8 px/frame, 0 running
        n_samples = 300
        normal_people = np.random.uniform(1, 8, n_samples)
        normal_density = np.random.uniform(0.05, 0.45, n_samples)
        normal_mean_spd = np.random.uniform(2.0, 7.5, n_samples)
        normal_max_spd = normal_mean_spd + np.random.uniform(1.0, 5.0, n_samples)
        normal_run_ratio = np.random.uniform(0.0, 0.1, n_samples)

        X_normal = np.column_stack(
            [
                normal_people,
                normal_density,
                normal_mean_spd,
                normal_max_spd,
                normal_run_ratio,
            ]
        )
        self.iso_forest.fit(X_normal)

    def evaluate_hazard(
        self,
        num_people: int,
        density_info: dict,
        motion_info: dict,
    ) -> dict:
        """Calculate composite hazard risk index (0-100%) and detect anomalies."""
        now = time.time()
        now_str = time.strftime("%H:%M:%S")

        self.count_history.append(num_people)

        # 1. Density Risk (0.0 to 1.0)
        d_risk = float(density_info.get("density_risk", 0.0))

        # 2. Motion / Velocity Risk (0.0 to 1.0)
        mean_speed = float(motion_info.get("mean_speed", 0.0))
        max_speed = float(motion_info.get("max_speed", 0.0))
        running_count = int(motion_info.get("running_count", 0))
        is_panic = bool(motion_info.get("is_panic_running", False))

        # Speed normalized (e.g. running thresh is 16px/frame)
        speed_factor = min(1.0, mean_speed / 14.0)
        running_factor = min(1.0, (running_count * 0.4))
        v_risk = float(np.clip(0.5 * speed_factor + 0.5 * running_factor, 0.0, 1.0))
        if is_panic:
            v_risk = max(v_risk, 0.75)

        # 3. Surge Rate Risk (Sudden influx of people in last few seconds)
        if len(self.count_history) >= 15:
            delta_count = num_people - self.count_history[0]
            surge_risk = float(np.clip(delta_count / 8.0, 0.0, 1.0))
        else:
            surge_risk = 0.0

        # 4. Anomaly Detection (Isolation Forest)
        run_ratio = running_count / max(1, num_people)
        sample = np.array(
            [[num_people, d_risk, mean_speed, max_speed, run_ratio]],
            dtype=np.float32,
        )
        try:
            iso_score = float(self.iso_forest.score_samples(sample)[0])  # [-0.8, 0.2]
            # Normalize to 0 (normal) to 1 (highly anomalous)
            anomaly_score = float(np.clip((0.15 - iso_score) / 0.45, 0.0, 1.0))
            is_anomaly = bool(self.iso_forest.predict(sample)[0] == -1)
        except Exception:
            anomaly_score = 0.0
            is_anomaly = False

        # Composite Hazard Risk Index (0 to 100)
        # Weights: 40% Density, 35% Velocity/Panic, 15% Surge, 10% Anomaly
        composite = (
            0.40 * d_risk + 0.35 * v_risk + 0.15 * surge_risk + 0.10 * anomaly_score
        )
        hazard_index = int(round(composite * 100))

        # A crowd stampede / congestion hazard requires multiple people
        if num_people <= 1:
            hazard_index = min(18, hazard_index)
            is_panic = False

        hazard_index = max(0, min(100, hazard_index))

        # Classify Hazard Level
        if (hazard_index >= 70 or is_panic) and num_people >= 3:
            level = "CRITICAL"
            status_desc = "CRITICAL HAZARD: Stampede / High Panic Risk Detected!"
            level_color = "#ef4444"
        elif hazard_index >= 40 and num_people >= 2:
            level = "WARNING"
            status_desc = "WARNING: Elevated Crowd Density / Rapid Movement"
            level_color = "#f59e0b"
        else:
            level = "SAFE"
            status_desc = "NORMAL: Crowd parameters within safe limits"
            level_color = "#10b981"

        # Check for specific incident triggers
        active_events = []
        if is_panic or running_count >= 2:
            active_events.append("Rapid Running / Panic Surge")
        if d_risk >= 0.65 or density_info.get("density_level") == "SEVERE":
            active_events.append("Severe Overcrowding Bottleneck")
        if surge_risk >= 0.6:
            active_events.append("Sudden Influx / Crowd Surge")
        if is_anomaly and level != "SAFE":
            active_events.append("Abnormal Behavioral Pattern (Isolation Forest)")

        # Log incident if alert triggered and cooldown elapsed
        if (level in ("WARNING", "CRITICAL") or active_events) and (now - self._last_alert_time) >= self._alert_cooldown:
            event_name = active_events[0] if active_events else f"{level} Risk Level ({hazard_index}%)"
            incident = {
                "id": len(self.incidents) + 1,
                "time": now_str,
                "timestamp": now,
                "level": level,
                "event": event_name,
                "hazard_score": hazard_index,
                "people_count": num_people,
                "density_level": density_info.get("density_level", "LOW"),
                "mean_speed": mean_speed,
            }
            self.incidents.append(incident)
            self._last_alert_time = now
            logger.warning("Hazard Incident Logged: %s [%s]", event_name, level)

        return {
            "hazard_score": hazard_index,
            "hazard_level": level,
            "level_color": level_color,
            "status_description": status_desc,
            "anomaly_score": round(anomaly_score, 2),
            "is_anomaly": is_anomaly,
            "active_events": active_events,
            "recent_incidents": self.incidents[-8:],  # Latest 8 for UI
            "total_incidents": len(self.incidents),
        }

    def get_all_incidents(self) -> List[Dict[str, Any]]:
        """Return all logged incidents."""
        return list(self.incidents)

    def clear_incidents(self) -> None:
        """Clear all logged incidents."""
        self.incidents.clear()

    def generate_csv_report(self) -> str:
        """Export all logged incidents to CSV string."""
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "Incident ID",
                "Time",
                "Hazard Level",
                "Event Description",
                "Hazard Score (%)",
                "People Count",
                "Density Level",
                "Mean Speed (px/f)",
            ]
        )
        for inc in self.incidents:
            writer.writerow(
                [
                    inc["id"],
                    inc["time"],
                    inc["level"],
                    inc["event"],
                    inc["hazard_score"],
                    inc["people_count"],
                    inc["density_level"],
                    inc["mean_speed"],
                ]
            )
        return output.getvalue()
