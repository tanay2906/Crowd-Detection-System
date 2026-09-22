"""
CrowdVision — YOLOv8-based Human Detector.

Loads a YOLOv8 model and filters results to *person* detections only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Detection data container ───────────────────────────────────


@dataclass
class Detection:
    """A single person detection."""

    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    center: Tuple[int, int]


# ── Detector ───────────────────────────────────────────────────


class HumanDetector:
    """YOLOv8-based human detection with confidence filtering."""

    _PERSON_CLASS_ID = 0  # COCO class 0 == person

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.5,
        device: str = "auto",
    ) -> None:
        """
        Parameters
        ----------
        model_path : str
            Path or name of a YOLOv8 model weights file.
        confidence : float
            Minimum confidence threshold (0.0 – 1.0).
        device : str
            ``'auto'`` | ``'cpu'`` | ``'cuda'`` | ``'mps'``.
        """
        self.confidence = confidence
        self._inference_time: float = 0.0

        # Resolve device
        if device == "auto":
            import torch
            if torch.cuda.is_available():
                self._device = "cuda"
            else:
                self._device = "cpu"
        else:
            self._device = device

        logger.info(
            "Loading YOLOv8 model '%s' on device '%s' …", model_path, self._device
        )
        self._model = YOLO(model_path)
        logger.info("Model loaded successfully.")

    # ── Public API ──────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run inference on *frame* and return person detections.

        Parameters
        ----------
        frame : np.ndarray
            BGR image (H×W×3).

        Returns
        -------
        list[Detection]
        """
        t0 = time.perf_counter()
        results = self._model(
            frame,
            conf=self.confidence,
            iou=0.45,  # Prevents merging close people in crowds
            device=self._device,
            classes=[self._PERSON_CLASS_ID],
            verbose=False,
        )
        self._inference_time = (time.perf_counter() - t0) * 1000  # ms

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id != self._PERSON_CLASS_ID:
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                bw = x2 - x1
                bh = y2 - y1

                # Discard noise boxes (too tiny or extreme aspect ratio)
                if bw < 10 or bh < 18:
                    continue
                if bw / max(1, bh) > 3.0:  # Humans rarely 3x wider than tall
                    continue

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                detections.append(
                    Detection(
                        bbox=(x1, y1, x2, y2),
                        confidence=conf,
                        center=(cx, cy),
                    )
                )
        return detections

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: List[Detection],
    ) -> np.ndarray:
        """Draw bounding boxes and labels on *frame*.

        Parameters
        ----------
        frame : np.ndarray
            Original BGR frame (will be copied).
        detections : list[Detection]
            Detections from :meth:`detect`.

        Returns
        -------
        np.ndarray
            Annotated copy of *frame*.
        """
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = (0, 255, 0)  # green
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label = f"Person {det.confidence:.0%}"
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
            )
            # Label background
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
            cv2.circle(annotated, det.center, 4, (0, 0, 255), -1)

        return annotated

    def get_inference_time(self) -> float:
        """Return the last inference time in milliseconds."""
        return self._inference_time
