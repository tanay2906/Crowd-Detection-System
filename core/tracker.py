"""
CrowdVision — ByteTrack-style Multi-Object Person Tracker.

Uses IoU-based Hungarian matching to assign persistent IDs to detected
persons across video frames.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.detector import Detection
from utils.geometry import build_iou_matrix
from utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Data container ─────────────────────────────────────────────


@dataclass
class TrackedPerson:
    """State of a single tracked person across frames."""

    track_id: int
    bbox: Tuple[int, int, int, int]         # current (x1, y1, x2, y2)
    center: Tuple[int, int]                 # current center point
    confidence: float                       # latest detection confidence
    trajectory: Deque[Tuple[int, int]] = field(default_factory=deque)
    age: int = 0                            # frames since last matched detection
    hits: int = 1                           # consecutive matched detections
    total_hits: int = 1                     # lifetime matched detections
    state: str = "tentative"                # tentative | confirmed | lost


# ── Tracker ────────────────────────────────────────────────────


class PersonTracker:
    """IoU-based multi-object tracker (ByteTrack-style).

    Lifecycle of a track::

        new detection  →  tentative  →  confirmed (hits ≥ min_hits)
                                ↓               ↓
                            deleted         no match → lost → deleted (age > max_age)
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        trajectory_length: int = 30,
    ) -> None:
        self._max_age = max_age
        self._min_hits = min_hits
        self._iou_threshold = iou_threshold
        self._trajectory_length = trajectory_length

        self._tracks: List[TrackedPerson] = []
        self._next_id: int = 1
        self._total_ids_assigned: int = 0

    # ── Public API ──────────────────────────────────────────────

    def update(self, detections: List[Detection]) -> List[TrackedPerson]:
        """Match *detections* against existing tracks and return updated list.

        Parameters
        ----------
        detections : list[Detection]
            Current-frame detections from :class:`HumanDetector`.

        Returns
        -------
        list[TrackedPerson]
            All active (non-deleted) tracks after this update.
        """
        # ----- 1. Build cost matrix & match ----------------------
        if self._tracks and detections:
            track_bboxes = [t.bbox for t in self._tracks]
            det_bboxes = [d.bbox for d in detections]
            iou_matrix = build_iou_matrix(track_bboxes, det_bboxes)

            # Hungarian matching (minimise cost = 1 - IoU)
            cost_matrix = 1.0 - iou_matrix
            row_indices, col_indices = linear_sum_assignment(cost_matrix)

            matched_tracks: set[int] = set()
            matched_dets: set[int] = set()

            for r, c in zip(row_indices, col_indices):
                if iou_matrix[r, c] >= self._iou_threshold:
                    matched_tracks.add(r)
                    matched_dets.add(c)
                    self._update_track(self._tracks[r], detections[c])
        else:
            matched_tracks = set()
            matched_dets = set()

        # ----- 2. Age unmatched tracks ---------------------------
        for idx, track in enumerate(self._tracks):
            if idx not in matched_tracks:
                track.age += 1
                track.hits = 0
                if track.state == "confirmed":
                    track.state = "lost"
                    logger.debug("Track %d → lost", track.track_id)

        # ----- 3. Create new tracks for unmatched detections -----
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                self._create_track(det)

        # ----- 4. Promote tentative → confirmed ------------------
        for track in self._tracks:
            if track.state == "tentative" and track.total_hits >= self._min_hits:
                track.state = "confirmed"
                logger.info("Track %d confirmed", track.track_id)

        # ----- 5. Delete dead tracks -----------------------------
        before = len(self._tracks)
        self._tracks = [t for t in self._tracks if t.age <= self._max_age]
        deleted = before - len(self._tracks)
        if deleted:
            logger.debug("Deleted %d expired track(s)", deleted)

        return self._tracks

    def get_active_tracks(self) -> List[TrackedPerson]:
        """Return all non-deleted tracks."""
        return list(self._tracks)

    @property
    def iou_threshold(self) -> float:
        """Current IoU matching threshold."""
        return self._iou_threshold

    @iou_threshold.setter
    def iou_threshold(self, value: float) -> None:
        self._iou_threshold = value

    @property
    def total_ids_assigned(self) -> int:
        """Total unique IDs ever created."""
        return self._total_ids_assigned

    def reset(self) -> None:
        """Clear all tracks and reset the ID counter."""
        self._tracks.clear()
        self._next_id = 1
        self._total_ids_assigned = 0
        logger.info("Tracker reset.")

    # ── Internal helpers ────────────────────────────────────────

    def _create_track(self, det: Detection) -> TrackedPerson:
        track = TrackedPerson(
            track_id=self._next_id,
            bbox=det.bbox,
            center=det.center,
            confidence=det.confidence,
            trajectory=deque(maxlen=self._trajectory_length),
        )
        track.trajectory.append(det.center)
        self._tracks.append(track)
        self._next_id += 1
        self._total_ids_assigned += 1
        logger.debug("Track %d created at %s", track.track_id, det.center)
        return track

    def _update_track(self, track: TrackedPerson, det: Detection) -> None:
        track.bbox = det.bbox
        track.center = det.center
        track.confidence = det.confidence
        track.trajectory.append(det.center)
        track.age = 0
        track.hits += 1
        track.total_hits += 1
        if track.state == "lost":
            track.state = "confirmed"
            logger.debug("Track %d re-confirmed", track.track_id)
