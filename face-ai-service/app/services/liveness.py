"""
Passive Liveness Detection Service (Clean Version)

This is a cleaned, syntax-safe implementation.
"""

from __future__ import annotations

import cv2
import numpy as np
from loguru import logger

from app.config.settings import get_settings
from app.schemas.response import LivenessDetail

settings = get_settings()


class LivenessService:
    """Passive liveness detector based on heuristic texture analysis."""

    def check(
        self,
        aligned_face: np.ndarray,
        det_score: float = 1.0,
    ) -> LivenessDetail:

        try:
            score = self._compute_liveness_score(
                aligned_face,
                det_score,
            )
        except Exception as exc:
            logger.bind(error=str(exc)).error(
                "Liveness analysis error"
            )
            score = 0.0

        return LivenessDetail(
            score=round(score, 4),
            is_live=score >= settings.liveness_threshold,
            method="passive_texture_analysis",
        )

    def _compute_liveness_score(
        self,
        face: np.ndarray,
        det_score: float,
    ) -> float:

        colour = self._colour_texture_score(face)
        gradient = self._gradient_score(face)
        noise = self._high_frequency_score(face)
        reflection = self._reflection_score(face)

        score = (
            colour * 0.35
            + gradient * 0.30
            + noise * 0.20
            + reflection * 0.15
        )

        if det_score < 0.7:
            score *= det_score / 0.7

        return float(np.clip(score, 0.0, 1.0))

    def _colour_texture_score(
        self,
        face: np.ndarray,
    ) -> float:

        hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV).astype(np.float32)

        sat_std = float(np.std(hsv[:, :, 1]))
        hue_std = float(np.std(hsv[:, :, 0]))

        sat = min(sat_std / 60.0, 1.0)
        hue = min(hue_std / 30.0, 1.0)

        return sat * 0.6 + hue * 0.4

    def _gradient_score(
        self,
        face: np.ndarray,
    ) -> float:

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, 3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, 3)

        mag = np.sqrt(sobelx ** 2 + sobely ** 2)

        grad_std = float(np.std(mag))

        threshold = settings.liveness_texture_grad_threshold

        return float(
            np.clip(
                grad_std / (threshold * 10),
                0.0,
                1.0,
            )
        )

    def _high_frequency_score(
        self,
        face: np.ndarray,
    ) -> float:

        gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

        if gray.dtype != np.uint8:
            gray = cv2.normalize(
                gray,
                None,
                0,
                255,
                cv2.NORM_MINMAX,
            ).astype(np.uint8)

        lap = cv2.Laplacian(
            gray,
            cv2.CV_64F,
        )

        lap_var = float(lap.var())

        return float(
            np.clip(
                lap_var / 500.0,
                0.0,
                1.0,
            )
        )

    def _reflection_score(
        self,
        face: np.ndarray,
    ) -> float:

        hsv = cv2.cvtColor(face, cv2.COLOR_BGR2HSV)

        value = hsv[:, :, 2].astype(np.float32)

        p95 = float(np.percentile(value, 95))
        mean = float(np.mean(value))

        ratio = p95 / (mean + 1e-6)

        return float(
            np.clip(
                (ratio - 1.0) / 1.5,
                0.0,
                1.0,
            )
        )
