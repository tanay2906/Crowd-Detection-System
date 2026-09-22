"""
CrowdVision Configuration Settings.

Centralised dataclass holding all runtime-configurable parameters.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    """Application configuration."""

    # ── Video source ────────────────────────────────────────────
    source: str | int = 0  # 0 = default webcam
    skip_frames: int = 1   # process every Nth frame

    # ── Detection ───────────────────────────────────────────────
    model_path: str = "yolov8n.pt"
    confidence: float = 0.5
    device: str = "auto"  # 'auto' | 'cpu' | 'cuda' | 'mps'

    # ── Display ─────────────────────────────────────────────────
    display: bool = True
    window_name: str = "CrowdVision"

    # ── Output ──────────────────────────────────────────────────
    save_output: Optional[str] = None       # path to save processed video
    screenshot_dir: str = "screenshots"

    # ── RTSP reconnect ──────────────────────────────────────────
    rtsp_max_retries: int = 3
    rtsp_retry_delay: float = 2.0  # seconds

    # ── Logging ─────────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: Optional[str] = None

    # ── Confidence adjustment step ──────────────────────────────
    confidence_step: float = 0.05
    confidence_min: float = 0.1
    confidence_max: float = 0.95

    # ── Tracker ─────────────────────────────────────────────────
    max_age: int = 30               # frames before a lost track is deleted
    min_hits: int = 3               # consecutive hits to confirm a track
    iou_threshold: float = 0.3      # minimum IoU to match track ↔ detection
    trajectory_length: int = 30     # max trajectory trail points

    @classmethod
    def from_args(cls, args) -> "Config":
        """Build a Config from an argparse.Namespace."""
        # Determine source type
        source = args.source
        if source.isdigit():
            source = int(source)

        return cls(
            source=source,
            confidence=args.confidence,
            display=args.display,
            save_output=args.save_output,
            skip_frames=args.skip_frames,
            max_age=getattr(args, "max_age", 30),
            min_hits=getattr(args, "min_hits", 3),
            iou_threshold=getattr(args, "iou_threshold", 0.3),
        )
