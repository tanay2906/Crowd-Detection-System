"""
CrowdVision — Thread-safe Video Capture.

Supports webcam indices, local video files, and RTSP streams with
automatic reconnection logic.
"""

from __future__ import annotations

import time
from typing import Dict, Tuple

import cv2
import numpy as np

from utils.logger import setup_logger

logger = setup_logger(__name__)


class VideoCapture:
    """Thread-safe video capture with multiple source support."""

    def __init__(self, source: int | str = 0) -> None:
        """
        Parameters
        ----------
        source : int | str
            Webcam index (int), video file path, or RTSP URL (str).
        """
        self._source = source
        self._cap: cv2.VideoCapture | None = None
        self._is_rtsp = isinstance(source, str) and source.lower().startswith("rtsp://")
        self._max_retries = 3
        self._retry_delay = 2.0
        self._dropped_frames = 0

    # ── Public API ──────────────────────────────────────────────

    def start(self) -> bool:
        """Initialize the capture device/file.

        Returns
        -------
        bool
            ``True`` when the source is successfully opened.

        Raises
        ------
        ValueError
            If the source cannot be opened after retries.
        """
        return self._open()

    def read(self) -> Tuple[bool, np.ndarray | None]:
        """Read the next frame.

        Returns
        -------
        tuple[bool, np.ndarray | None]
            ``(success, frame)``
        """
        if self._cap is None or not self._cap.isOpened():
            if self._is_rtsp:
                logger.warning("Stream lost — attempting reconnect …")
                if not self._reconnect():
                    return False, None
            else:
                return False, None

        ret, frame = self._cap.read()
        if not ret:
            self._dropped_frames += 1
            if self._dropped_frames % 30 == 1:
                logger.warning(
                    "Dropped frame (total dropped: %d)", self._dropped_frames
                )
            if self._is_rtsp:
                if self._reconnect():
                    return self._cap.read()
            return False, None
        return True, frame

    def get_properties(self) -> Dict[str, float]:
        """Return capture properties.

        Returns
        -------
        dict
            ``{fps, width, height, total_frames}``
        """
        if self._cap is None:
            return {"fps": 0, "width": 0, "height": 0, "total_frames": 0}
        return {
            "fps": self._cap.get(cv2.CAP_PROP_FPS),
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "total_frames": int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        }

    def is_opened(self) -> bool:
        """Check whether the source is currently open."""
        return self._cap is not None and self._cap.isOpened()

    def release(self) -> None:
        """Release the underlying capture resource."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Video source released.")

    # ── Internals ───────────────────────────────────────────────

    def _open(self) -> bool:
        """Open the video source (with retries for RTSP)."""
        attempts = self._max_retries if self._is_rtsp else 1
        for attempt in range(1, attempts + 1):
            self._cap = cv2.VideoCapture(self._source)
            if self._cap.isOpened():
                props = self.get_properties()
                logger.info(
                    "Opened source '%s' — %dx%d @ %.1f FPS",
                    self._source,
                    props["width"],
                    props["height"],
                    props["fps"],
                )
                return True
            logger.warning(
                "Attempt %d/%d — failed to open source '%s'",
                attempt,
                attempts,
                self._source,
            )
            if attempt < attempts:
                time.sleep(self._retry_delay)

        raise ValueError(
            f"Cannot open video source '{self._source}' after {attempts} attempt(s). "
            "Check the source path / index / URL."
        )

    def _reconnect(self) -> bool:
        """Attempt to reconnect an RTSP stream."""
        self.release()
        for attempt in range(1, self._max_retries + 1):
            logger.info("RTSP reconnect attempt %d/%d …", attempt, self._max_retries)
            self._cap = cv2.VideoCapture(self._source)
            if self._cap.isOpened():
                logger.info("RTSP reconnected on attempt %d.", attempt)
                return True
            time.sleep(self._retry_delay)
        logger.error("RTSP reconnection failed after %d attempts.", self._max_retries)
        return False

    # ── Context manager support ─────────────────────────────────

    def __enter__(self) -> "VideoCapture":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.release()
