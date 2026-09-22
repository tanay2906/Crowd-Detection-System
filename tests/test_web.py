"""
Unit tests for CrowdVision Web Pipeline and FastAPI Backend.
"""

import os
import sys
import time
import unittest
from fastapi.testclient import TestClient

# Ensure crowdvision root is in path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from web_pipeline import WebPipelineManager
from web_app import app, pipeline


class TestWebPipeline(unittest.TestCase):
    """Test the WebPipelineManager in synthetic demo mode."""

    @classmethod
    def setUpClass(cls):
        cls.pipe = WebPipelineManager(
            model_path="yolov8n.pt",
            default_source="demo",
            confidence=0.5,
        )
        cls.pipe.start()
        # Give worker a moment to process initial demo frames
        time.sleep(1.0)

    @classmethod
    def tearDownClass(cls):
        cls.pipe.stop()

    def test_telemetry_keys(self):
        tel = self.pipe.get_telemetry()
        expected_keys = {
            "people_count",
            "active_tracks",
            "total_ids",
            "fps",
            "inference_ms",
            "source",
            "paused",
            "confidence",
            "iou_threshold",
            "is_camera_open",
            "status_message",
            "history",
        }
        for k in expected_keys:
            self.assertIn(k, tel)

    def test_set_confidence(self):
        updated = self.pipe.set_confidence(0.75)
        self.assertAlmostEqual(updated, 0.75)
        self.assertAlmostEqual(self.pipe.confidence, 0.75)
        self.assertAlmostEqual(self.pipe.detector.confidence, 0.75)

    def test_set_iou_threshold(self):
        updated = self.pipe.set_iou_threshold(0.45)
        self.assertAlmostEqual(updated, 0.45)
        self.assertAlmostEqual(self.pipe.tracker.iou_threshold, 0.45)

    def test_toggle_pause(self):
        curr_paused = self.pipe.get_telemetry()["paused"]
        new_paused = self.pipe.toggle_pause()
        self.assertEqual(new_paused, not curr_paused)
        # Toggle back
        self.pipe.toggle_pause()

    def test_reset_tracker(self):
        self.pipe.reset_tracker()
        tel = self.pipe.get_telemetry()
        self.assertEqual(tel["active_tracks"], 0)
        self.assertEqual(tel["total_ids"], 0)

    def test_take_screenshot(self):
        fname = self.pipe.take_screenshot()
        self.assertIsNotNone(fname)
        self.assertTrue(fname.endswith(".png"))
        full_path = os.path.join(self.pipe.screenshot_dir, fname)
        self.assertTrue(os.path.exists(full_path))
        # Cleanup
        if os.path.exists(full_path):
            os.remove(full_path)


class TestWebAPI(unittest.TestCase):
    """Test the REST endpoints of the FastAPI web application."""

    def setUp(self):
        self.client = TestClient(app)

    def test_root_index(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("CrowdGuard", res.text)
        self.assertIn("video-stream", res.text)

    def test_api_stats(self):
        res = self.client.get("/api/stats")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("people_count", data)
        self.assertIn("fps", data)

    def test_api_settings(self):
        res = self.client.post("/api/settings", json={"confidence": 0.65, "iou_threshold": 0.35})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertAlmostEqual(data["settings"]["confidence"], 0.65)
        self.assertAlmostEqual(data["settings"]["iou_threshold"], 0.35)

    def test_api_action_pause(self):
        res = self.client.post("/api/action/pause")
        self.assertEqual(res.status_code, 200)
        self.assertIn("paused", res.json())
        # Restore pause state
        self.client.post("/api/action/pause")

    def test_api_action_reset_tracker(self):
        res = self.client.post("/api/action/reset_tracker")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")

    def test_api_screenshots(self):
        res = self.client.get("/api/screenshots")
        self.assertEqual(res.status_code, 200)
        self.assertIn("screenshots", res.json())
