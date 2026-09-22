"""
Unit tests for Crowd Density, Motion Analysis, and Hazard Prediction Engines.
"""

from collections import deque
import os
import sys
import unittest
import numpy as np
from fastapi.testclient import TestClient

# Ensure crowdvision root is in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.density import CrowdDensityEstimator
from core.motion import CrowdMotionAnalyzer
from core.hazard_predictor import HazardPredictor
from core.tracker import TrackedPerson
from web_app import app


class TestDensityEstimator(unittest.TestCase):
    """Test Gaussian KDE crowd density estimation and heatmaps."""

    def setUp(self):
        self.estimator = CrowdDensityEstimator(gaussian_radius=30, grid_downsample=2)

    def test_empty_density(self):
        dmap = self.estimator.compute_density_map((240, 320), [])
        self.assertEqual(dmap.shape, (240, 320))
        self.assertEqual(np.max(dmap), 0.0)
        res = self.estimator.analyze_density(dmap, 0)
        self.assertEqual(res["density_level"], "LOW")
        self.assertEqual(res["density_risk"], 0.0)

    def test_clustered_density(self):
        # 10 people clustered closely
        centers = [(100 + i * 2, 100 + i * 2) for i in range(10)]
        dmap = self.estimator.compute_density_map((240, 320), centers)
        self.assertGreater(float(np.max(dmap)), 1.0)
        res = self.estimator.analyze_density(dmap, len(centers))
        self.assertIn(res["density_level"], ("MODERATE", "HIGH", "SEVERE"))
        self.assertGreater(res["density_risk"], 0.3)

    def test_heatmap_overlay(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        centers = [(100, 100), (120, 120)]
        dmap = self.estimator.compute_density_map((240, 320), centers)
        blended = self.estimator.render_heatmap_overlay(frame, dmap, alpha=0.5)
        self.assertEqual(blended.shape, frame.shape)
        # Should have colored pixels where density is high
        self.assertGreater(np.max(blended), 0)


class TestMotionAnalyzer(unittest.TestCase):
    """Test velocity tracking and running / panic detection."""

    def setUp(self):
        self.analyzer = CrowdMotionAnalyzer(running_speed_threshold=15.0)

    def test_stationary_person(self):
        tp = TrackedPerson(
            track_id=1,
            bbox=(10, 10, 50, 90),
            center=(30, 50),
            confidence=0.9,
            trajectory=deque([(30, 50), (30, 50), (30, 50)]),
        )
        res = self.analyzer.analyze_tracks([tp])
        self.assertEqual(res["stationary_count"], 1)
        self.assertEqual(res["running_count"], 0)
        self.assertFalse(res["is_panic_running"])

    def test_running_person(self):
        tp = TrackedPerson(
            track_id=1,
            bbox=(10, 10, 50, 90),
            center=(150, 50),
            confidence=0.9,
            trajectory=deque([(30, 50), (70, 50), (110, 50), (150, 50)]),
        )
        res = self.analyzer.analyze_tracks([tp])
        self.assertGreater(res["mean_speed"], 15.0)
        self.assertEqual(res["running_count"], 1)


class TestHazardPredictor(unittest.TestCase):
    """Test composite hazard risk evaluation and incident logging."""

    def setUp(self):
        self.predictor = HazardPredictor()

    def test_safe_conditions(self):
        res = self.predictor.evaluate_hazard(
            num_people=2,
            density_info={"density_risk": 0.1, "density_level": "LOW"},
            motion_info={"mean_speed": 4.0, "max_speed": 5.0, "running_count": 0, "is_panic_running": False},
        )
        self.assertEqual(res["hazard_level"], "SAFE")
        self.assertLess(res["hazard_score"], 40)

    def test_critical_panic_conditions(self):
        res = self.predictor.evaluate_hazard(
            num_people=12,
            density_info={"density_risk": 0.85, "density_level": "SEVERE"},
            motion_info={"mean_speed": 22.0, "max_speed": 28.0, "running_count": 4, "is_panic_running": True},
        )
        self.assertEqual(res["hazard_level"], "CRITICAL")
        self.assertGreaterEqual(res["hazard_score"], 70)
        self.assertGreater(len(res["active_events"]), 0)

    def test_incident_logging_and_csv_export(self):
        self.predictor.clear_incidents()
        # Trigger an alert
        self.predictor.evaluate_hazard(
            num_people=15,
            density_info={"density_risk": 0.9, "density_level": "SEVERE"},
            motion_info={"mean_speed": 25.0, "max_speed": 30.0, "running_count": 5, "is_panic_running": True},
        )
        incidents = self.predictor.get_all_incidents()
        self.assertGreater(len(incidents), 0)

        csv_text = self.predictor.generate_csv_report()
        self.assertIn("Incident ID", csv_text)
        self.assertIn("CRITICAL", csv_text)


class TestHazardWebRoutes(unittest.TestCase):
    """Test REST API routes for view options and alert export."""

    def setUp(self):
        self.client = TestClient(app)

    def test_view_options_route(self):
        res = self.client.post("/api/view_options", json={"show_heatmap": True, "show_boxes": False})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["view_options"]["show_heatmap"])
        self.assertFalse(data["view_options"]["show_boxes"])

    def test_alerts_and_export_routes(self):
        res = self.client.get("/api/alerts")
        self.assertEqual(res.status_code, 200)
        self.assertIn("incidents", res.json())

        res_csv = self.client.get("/api/alerts/export")
        self.assertEqual(res_csv.status_code, 200)
        self.assertIn("Incident ID", res_csv.text)
