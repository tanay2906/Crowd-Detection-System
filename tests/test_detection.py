"""
CrowdVision — Unit Tests.

Uses ``unittest`` with numpy-generated dummy frames so that no physical
camera or real video file is required.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

# Ensure the project root is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from core.detector import Detection, HumanDetector
from core.tracker import PersonTracker, TrackedPerson
from core.video_capture import VideoCapture
from utils.config import Config
from utils.geometry import build_iou_matrix, compute_iou


# ═════════════════════════════════════════════════════════════════
#  Detection dataclass
# ═════════════════════════════════════════════════════════════════


class TestDetectionDataclass(unittest.TestCase):
    """Verify the Detection dataclass behaves correctly."""

    def test_creation(self):
        det = Detection(bbox=(10, 20, 100, 200), confidence=0.85, center=(55, 110))
        self.assertEqual(det.bbox, (10, 20, 100, 200))
        self.assertAlmostEqual(det.confidence, 0.85)
        self.assertEqual(det.center, (55, 110))

    def test_multiple_detections(self):
        dets = [
            Detection(bbox=(0, 0, 50, 50), confidence=0.9, center=(25, 25)),
            Detection(bbox=(60, 60, 120, 120), confidence=0.7, center=(90, 90)),
        ]
        self.assertEqual(len(dets), 2)
        self.assertGreater(dets[0].confidence, dets[1].confidence)


# ═════════════════════════════════════════════════════════════════
#  HumanDetector
# ═════════════════════════════════════════════════════════════════


class TestHumanDetector(unittest.TestCase):
    """Test the HumanDetector class (requires model download on first run)."""

    @classmethod
    def setUpClass(cls):
        cls.detector = HumanDetector(
            model_path="yolov8n.pt", confidence=0.5, device="cpu"
        )

    def test_model_loaded(self):
        self.assertIsNotNone(self.detector._model)

    def test_detect_blank_frame(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        dets = self.detector.detect(blank)
        self.assertIsInstance(dets, list)
        self.assertEqual(len(dets), 0)

    def test_inference_time_positive(self):
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        self.detector.detect(blank)
        self.assertGreater(self.detector.get_inference_time(), 0.0)

    def test_draw_detections_returns_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        det = Detection(bbox=(10, 10, 100, 100), confidence=0.8, center=(55, 55))
        result = self.detector.draw_detections(frame, [det])
        self.assertEqual(result.shape, frame.shape)
        self.assertFalse(np.array_equal(result, frame))

    def test_draw_empty_detections(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = self.detector.draw_detections(frame, [])
        self.assertTrue(np.array_equal(result, frame))

    def test_confidence_attribute(self):
        self.assertAlmostEqual(self.detector.confidence, 0.5)
        self.detector.confidence = 0.7
        self.assertAlmostEqual(self.detector.confidence, 0.7)
        self.detector.confidence = 0.5  # reset


# ═════════════════════════════════════════════════════════════════
#  Geometry helpers
# ═════════════════════════════════════════════════════════════════


class TestGeometry(unittest.TestCase):
    """Test IoU computation utilities."""

    def test_identical_boxes(self):
        iou = compute_iou((0, 0, 100, 100), (0, 0, 100, 100))
        self.assertAlmostEqual(iou, 1.0)

    def test_no_overlap(self):
        iou = compute_iou((0, 0, 50, 50), (100, 100, 200, 200))
        self.assertAlmostEqual(iou, 0.0)

    def test_partial_overlap(self):
        iou = compute_iou((0, 0, 100, 100), (50, 50, 150, 150))
        expected = 2500 / (10000 + 10000 - 2500)  # 50*50 / (100*100 + 100*100 - 50*50)
        self.assertAlmostEqual(iou, expected, places=4)

    def test_contained_box(self):
        iou = compute_iou((0, 0, 200, 200), (50, 50, 100, 100))
        self.assertGreater(iou, 0.0)
        self.assertLess(iou, 1.0)

    def test_zero_area_box(self):
        iou = compute_iou((0, 0, 0, 0), (0, 0, 100, 100))
        self.assertAlmostEqual(iou, 0.0)

    def test_build_iou_matrix_shape(self):
        tracks = [(0, 0, 100, 100), (200, 200, 300, 300)]
        dets = [(10, 10, 110, 110), (50, 50, 150, 150), (210, 210, 310, 310)]
        mat = build_iou_matrix(tracks, dets)
        self.assertEqual(mat.shape, (2, 3))

    def test_build_iou_matrix_values(self):
        tracks = [(0, 0, 100, 100)]
        dets = [(0, 0, 100, 100)]
        mat = build_iou_matrix(tracks, dets)
        self.assertAlmostEqual(mat[0, 0], 1.0)


# ═════════════════════════════════════════════════════════════════
#  PersonTracker
# ═════════════════════════════════════════════════════════════════


class TestPersonTracker(unittest.TestCase):
    """Test the IoU-based person tracker."""

    def setUp(self):
        self.tracker = PersonTracker(
            max_age=5, min_hits=2, iou_threshold=0.3, trajectory_length=10
        )

    def test_single_detection_creates_track(self):
        det = Detection(bbox=(10, 10, 60, 60), confidence=0.9, center=(35, 35))
        tracks = self.tracker.update([det])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].track_id, 1)
        self.assertEqual(tracks[0].state, "tentative")

    def test_track_confirms_after_min_hits(self):
        det = Detection(bbox=(10, 10, 60, 60), confidence=0.9, center=(35, 35))
        self.tracker.update([det])
        # Same-ish position → should match and accumulate hits
        det2 = Detection(bbox=(12, 12, 62, 62), confidence=0.88, center=(37, 37))
        tracks = self.tracker.update([det2])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].state, "confirmed")  # min_hits=2

    def test_multiple_detections_unique_ids(self):
        dets = [
            Detection(bbox=(0, 0, 50, 50), confidence=0.9, center=(25, 25)),
            Detection(bbox=(200, 200, 300, 300), confidence=0.8, center=(250, 250)),
        ]
        tracks = self.tracker.update(dets)
        ids = {t.track_id for t in tracks}
        self.assertEqual(len(ids), 2)

    def test_lost_track_deleted_after_max_age(self):
        det = Detection(bbox=(10, 10, 60, 60), confidence=0.9, center=(35, 35))
        self.tracker.update([det])
        # Send empty detections for max_age + 1 frames
        for _ in range(6):
            tracks = self.tracker.update([])
        self.assertEqual(len(tracks), 0)

    def test_total_ids_assigned(self):
        d1 = Detection(bbox=(0, 0, 50, 50), confidence=0.9, center=(25, 25))
        d2 = Detection(bbox=(200, 200, 300, 300), confidence=0.8, center=(250, 250))
        self.tracker.update([d1])
        self.tracker.update([d2])
        self.assertEqual(self.tracker.total_ids_assigned, 2)

    def test_reset(self):
        det = Detection(bbox=(10, 10, 60, 60), confidence=0.9, center=(35, 35))
        self.tracker.update([det])
        self.tracker.reset()
        self.assertEqual(len(self.tracker.get_active_tracks()), 0)
        self.assertEqual(self.tracker.total_ids_assigned, 0)

    def test_trajectory_grows(self):
        det = Detection(bbox=(10, 10, 60, 60), confidence=0.9, center=(35, 35))
        self.tracker.update([det])
        det2 = Detection(bbox=(12, 12, 62, 62), confidence=0.88, center=(37, 37))
        tracks = self.tracker.update([det2])
        self.assertEqual(len(tracks[0].trajectory), 2)

    def test_trajectory_max_length(self):
        """Trajectory deque should not exceed trajectory_length."""
        tracker = PersonTracker(max_age=100, min_hits=1, trajectory_length=5)
        for i in range(20):
            det = Detection(
                bbox=(10 + i, 10 + i, 60 + i, 60 + i),
                confidence=0.9,
                center=(35 + i, 35 + i),
            )
            tracks = tracker.update([det])
        self.assertLessEqual(len(tracks[0].trajectory), 5)


# ═════════════════════════════════════════════════════════════════
#  VideoCapture (error handling)
# ═════════════════════════════════════════════════════════════════


class TestVideoCapture(unittest.TestCase):
    """Test VideoCapture error handling (no real camera needed)."""

    def test_invalid_source_raises(self):
        vc = VideoCapture("nonexistent_file_that_does_not_exist.mp4")
        with self.assertRaises(ValueError):
            vc.start()

    def test_properties_before_start(self):
        vc = VideoCapture(0)
        props = vc.get_properties()
        self.assertEqual(props["fps"], 0)

    def test_release_without_start(self):
        vc = VideoCapture(0)
        vc.release()  # should not raise


# ═════════════════════════════════════════════════════════════════
#  Config
# ═════════════════════════════════════════════════════════════════


class TestConfig(unittest.TestCase):
    """Test Config defaults and factory."""

    def test_defaults(self):
        cfg = Config()
        self.assertEqual(cfg.source, 0)
        self.assertAlmostEqual(cfg.confidence, 0.5)
        self.assertTrue(cfg.display)
        self.assertEqual(cfg.skip_frames, 1)
        self.assertEqual(cfg.max_age, 30)
        self.assertEqual(cfg.min_hits, 3)

    def test_from_args(self):
        class FakeArgs:
            source = "2"
            confidence = 0.6
            display = False
            save_output = "out.mp4"
            skip_frames = 3
            max_age = 50
            min_hits = 5
            iou_threshold = 0.4

        cfg = Config.from_args(FakeArgs())
        self.assertEqual(cfg.source, 2)
        self.assertAlmostEqual(cfg.confidence, 0.6)
        self.assertFalse(cfg.display)
        self.assertEqual(cfg.max_age, 50)
        self.assertEqual(cfg.min_hits, 5)
        self.assertAlmostEqual(cfg.iou_threshold, 0.4)


if __name__ == "__main__":
    unittest.main()
