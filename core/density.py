"""
CrowdVision — Real-Time Spatial Crowd Density & Heatmap Engine.

Estimates spatial concentration of people in video frames using Gaussian
kernel accumulation, providing quantitative density metrics and color-coded
heatmaps for early stampede / overcrowding detection.
"""

from __future__ import annotations

from typing import List, Tuple
import cv2
import numpy as np


class CrowdDensityEstimator:
    """Computes spatial crowd density and generates overlay heatmaps."""

    def __init__(
        self,
        gaussian_radius: int = 45,
        grid_downsample: int = 4,
        low_thresh: float = 0.15,
        mod_thresh: float = 0.35,
        high_thresh: float = 0.60,
    ) -> None:
        """
        Parameters
        ----------
        gaussian_radius : int
            Radius of the Gaussian kernel representing each person.
        grid_downsample : int
            Downsampling factor for high-speed density calculation.
        """
        self.radius = gaussian_radius
        self.downsample = max(1, grid_downsample)
        self.low_thresh = low_thresh
        self.mod_thresh = mod_thresh
        self.high_thresh = high_thresh

        # Pre-compute standard Gaussian kernel
        ksize = self.radius * 2 + 1
        x = np.arange(ksize) - self.radius
        y = np.arange(ksize) - self.radius
        xx, yy = np.meshgrid(x, y)
        sigma = self.radius / 2.5
        kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        self._kernel = (kernel / kernel.max()).astype(np.float32)

    def compute_density_map(
        self,
        frame_shape: Tuple[int, int],
        centers: List[Tuple[int, int]],
    ) -> np.ndarray:
        """Accumulate Gaussian density for all person centers.

        Parameters
        ----------
        frame_shape : (height, width)
        centers : List of (x, y) centroids

        Returns
        -------
        np.ndarray
            Floating point density map of shape (height, width) in [0, 1].
        """
        h, w = frame_shape[:2]
        if not centers:
            return np.zeros((h, w), dtype=np.float32)

        # Downsample for 60fps performance
        ds = self.downsample
        dh, dw = max(1, h // ds), max(1, w // ds)
        density_small = np.zeros((dh, dw), dtype=np.float32)

        ksize = self._kernel.shape[0]
        half_k = ksize // 2

        for cx, cy in centers:
            sx = int(cx / ds)
            sy = int(cy / ds)

            x1 = max(0, sx - half_k)
            y1 = max(0, sy - half_k)
            x2 = min(dw, sx + half_k + 1)
            y2 = min(dh, sy + half_k + 1)

            kx1 = max(0, half_k - (sx - x1))
            ky1 = max(0, half_k - (sy - y1))
            kx2 = kx1 + (x2 - x1)
            ky2 = ky1 + (y2 - y1)

            if x2 > x1 and y2 > y1 and kx2 > kx1 and ky2 > ky1:
                density_small[y1:y2, x1:x2] += self._kernel[ky1:ky2, kx1:kx2]

        # Resize back to full frame
        density_full = cv2.resize(
            density_small, (w, h), interpolation=cv2.INTER_LINEAR
        )
        return density_full

    def analyze_density(
        self,
        density_map: np.ndarray,
        num_people: int,
    ) -> dict:
        """Calculate quantitative crowd density metrics and level."""
        if density_map.size == 0 or num_people == 0:
            return {
                "density_level": "LOW",
                "peak_density": 0.0,
                "avg_density": 0.0,
                "crowded_area_ratio": 0.0,
                "density_risk": 0.0,
            }

        peak_density = float(np.max(density_map))
        # Area where density is significant (> 0.2)
        crowded_pixels = np.count_nonzero(density_map > 0.2)
        crowded_area_ratio = float(crowded_pixels / density_map.size)

        # Composite density risk (0.0 to 1.0) based on both person count & spatial peak
        # E.g., peak of 3 overlapping people or high crowded area ratio
        count_factor = min(1.0, num_people / 15.0)
        peak_factor = min(1.0, peak_density / 3.0)
        density_risk = float(np.clip(0.5 * count_factor + 0.5 * peak_factor, 0.0, 1.0))

        if density_risk >= self.high_thresh or peak_density >= 3.5:
            level = "SEVERE"
        elif density_risk >= self.mod_thresh:
            level = "HIGH"
        elif density_risk >= self.low_thresh:
            level = "MODERATE"
        else:
            level = "LOW"

        return {
            "density_level": level,
            "peak_density": round(peak_density, 2),
            "avg_density": round(float(np.mean(density_map)), 3),
            "crowded_area_ratio": round(crowded_area_ratio, 3),
            "density_risk": round(density_risk, 2),
        }

    def render_heatmap_overlay(
        self,
        frame: np.ndarray,
        density_map: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Blend a color-coded heatmap onto the original frame.

        Parameters
        ----------
        frame : np.ndarray (H x W x 3) BGR image
        density_map : np.ndarray (H x W) floating point map
        alpha : float blending opacity

        Returns
        -------
        np.ndarray
            Frame with visual heatmap overlay.
        """
        if density_map.max() <= 0.01:
            return frame

        # Normalize 0-255 using a reasonable scale (saturation around density = 2.5)
        norm = np.clip(density_map / 2.5 * 255.0, 0, 255).astype(np.uint8)
        color_map = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

        # Create transparency mask: only blend where density exists
        mask = (norm > 25).astype(np.float32)[:, :, np.newaxis]

        blended = (
            frame.astype(np.float32) * (1.0 - mask * alpha)
            + color_map.astype(np.float32) * (mask * alpha)
        ).astype(np.uint8)

        return blended
