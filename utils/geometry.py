"""
CrowdVision — Geometry Helpers.

Pure functions for Intersection-over-Union (IoU) computation used by the
tracker's matching stage.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


def compute_iou(
    bbox_a: Tuple[int, int, int, int],
    bbox_b: Tuple[int, int, int, int],
) -> float:
    """Compute IoU between two bounding boxes.

    Parameters
    ----------
    bbox_a, bbox_b : tuple[int, int, int, int]
        Bounding boxes as ``(x1, y1, x2, y2)``.

    Returns
    -------
    float
        IoU value in ``[0.0, 1.0]``.
    """
    x1 = max(bbox_a[0], bbox_b[0])
    y1 = max(bbox_a[1], bbox_b[1])
    x2 = min(bbox_a[2], bbox_b[2])
    y2 = min(bbox_a[3], bbox_b[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = (bbox_a[2] - bbox_a[0]) * (bbox_a[3] - bbox_a[1])
    area_b = (bbox_b[2] - bbox_b[0]) * (bbox_b[3] - bbox_b[1])
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def build_iou_matrix(
    track_bboxes: List[Tuple[int, int, int, int]],
    detection_bboxes: List[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Build an IoU cost matrix between existing tracks and new detections.

    Parameters
    ----------
    track_bboxes : list[tuple]
        Bounding boxes of current tracks (rows).
    detection_bboxes : list[tuple]
        Bounding boxes of new detections (columns).

    Returns
    -------
    np.ndarray
        Shape ``(len(track_bboxes), len(detection_bboxes))`` with IoU values.
    """
    n_tracks = len(track_bboxes)
    n_dets = len(detection_bboxes)
    iou_matrix = np.zeros((n_tracks, n_dets), dtype=np.float64)
    for t in range(n_tracks):
        for d in range(n_dets):
            iou_matrix[t, d] = compute_iou(track_bboxes[t], detection_bboxes[d])
    return iou_matrix
