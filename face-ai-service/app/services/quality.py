"""
Face Quality Service.

Validates that an image / detected face meets the minimum quality
standards required for reliable face recognition.

Checks performed:
  1. Blur (Laplacian variance)
  2. Brightness (mean pixel intensity)
  3. Contrast (RMS standard deviation)
  4. Face size (minimum bounding-box dimension)
  5. Pose angle (yaw, pitch, roll from InsightFace pose attribute)
  6. Single face constraint
  7. Image resolution

Each check contributes to a composite quality score (0–100).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from loguru import logger

from app.config.settings import get_settings
from app.schemas.response import QualityDetail
from app.utils.image import get_image_stats

settings = get_settings()


class FaceQualityService:
    """
    Computes a quality score and a detailed quality breakdown for a face image.
    """

    def evaluate(
        self,
        img: np.ndarray,
        face=None,
        num_faces: int = 1,
    ) -> QualityDetail:
        """
        Run all quality checks and return a QualityDetail object.

        Args:
            img:       Full BGR image (original resolution).
            face:      InsightFace Face object (may be None for resolution-only checks).
            num_faces: Total number of faces detected in the image.

        Returns:
            QualityDetail with all sub-scores and a composite score (0-100).
        """
        mean_brightness, rms_contrast, laplacian_var = get_image_stats(img)

        # ------------------------------------------------------------------ #
        # Boolean flags
        # ------------------------------------------------------------------ #
        is_blurry = laplacian_var < settings.blur_threshold
        is_too_dark = mean_brightness < settings.min_brightness
        is_overexposed = mean_brightness > settings.max_brightness
        poor_contrast = rms_contrast < settings.min_contrast
        has_single_face = num_faces == 1

        # Face size
        face_size = 0
        face_too_small = True
        if face is not None and face.bbox is not None:
            bbox = face.bbox
            w = float(bbox[2] - bbox[0])
            h = float(bbox[3] - bbox[1])
            face_size = int(min(w, h))
            face_too_small = face_size < settings.min_face_size

        # Pose angle — use the maximum absolute value across yaw, pitch, roll
        pose_angle = 0.0
        if face is not None and hasattr(face, "pose") and face.pose is not None:
            # InsightFace returns pose as [yaw, pitch, roll] in degrees
            pose_angle = float(np.max(np.abs(face.pose)))
        pose_ok = pose_angle <= settings.max_pose_angle

        # ------------------------------------------------------------------ #
        # Composite quality score (weighted contributions)
        # ------------------------------------------------------------------ #
        score = self._compute_score(
            laplacian_var=laplacian_var,
            mean_brightness=mean_brightness,
            rms_contrast=rms_contrast,
            face_size=face_size,
            pose_angle=pose_angle,
            has_single_face=has_single_face,
        )

        all_passed = (
            not is_blurry
            and not is_too_dark
            and not is_overexposed
            and not poor_contrast
            and has_single_face
            and not face_too_small
            and pose_ok
        )

        detail = QualityDetail(
            score=round(score, 2),
            blur_score=round(laplacian_var, 4),
            brightness=round(mean_brightness, 2),
            contrast=round(rms_contrast, 2),
            face_size=face_size,
            pose_angle=round(pose_angle, 2),
            is_blurry=is_blurry,
            is_too_dark=is_too_dark,
            is_overexposed=is_overexposed,
            has_single_face=has_single_face,
            face_too_small=face_too_small,
            poor_contrast=poor_contrast,
            passed=all_passed,
        )

        logger.bind(
            score=detail.score,
            passed=detail.passed,
            is_blurry=is_blurry,
            is_too_dark=is_too_dark,
            face_size=face_size,
            pose_angle=pose_angle,
        ).debug("Quality evaluation complete")
        return detail

    def _compute_score(
        self,
        laplacian_var: float,
        mean_brightness: float,
        rms_contrast: float,
        face_size: int,
        pose_angle: float,
        has_single_face: bool,
    ) -> float:
        """
        Compute a composite 0-100 quality score from individual metrics.

        Each sub-score is clamped to [0, 1] then weighted.

        Weights (sum to 1.0):
          blur       : 0.30
          brightness : 0.20
          contrast   : 0.15
          face_size  : 0.20
          pose       : 0.10
          single_face: 0.05
        """
        # -- Blur: sigmoid-like ramp, saturates well above threshold
        blur_score = min(laplacian_var / (settings.blur_threshold * 3), 1.0)

        # -- Brightness: peaks around midpoint (127), falls off toward extremes
        mid = 127.0
        brightness_deviation = abs(mean_brightness - mid) / mid
        brightness_score = max(0.0, 1.0 - brightness_deviation)

        # -- Contrast
        contrast_score = min(rms_contrast / (settings.min_contrast * 3), 1.0)

        # -- Face size
        face_size_score = min(face_size / (settings.min_face_size * 3), 1.0)

        # -- Pose: linear decay from 0° (score=1) to max_pose_angle (score=0)
        pose_score = max(0.0, 1.0 - pose_angle / settings.max_pose_angle)

        # -- Single face
        single_face_score = 1.0 if has_single_face else 0.0

        composite = (
            blur_score * 0.30
            + brightness_score * 0.20
            + contrast_score * 0.15
            + face_size_score * 0.20
            + pose_score * 0.10
            + single_face_score * 0.05
        )
        return round(composite * 100.0, 2)

    def get_rejection_reason(self, detail: QualityDetail) -> Optional[str]:
        """
        Return a human-readable rejection reason for the first failing check,
        or None if all checks passed.

        Args:
            detail: QualityDetail from evaluate().

        Returns:
            Rejection reason string, or None.
        """
        if not detail.has_single_face:
            return "Multiple faces or no face detected"
        if detail.face_too_small:
            return f"Face too small ({detail.face_size}px < {settings.min_face_size}px minimum)"
        if detail.is_blurry:
            return f"Image is blurry (blur score {detail.blur_score:.1f} < threshold {settings.blur_threshold})"
        if detail.is_too_dark:
            return f"Image is too dark (brightness {detail.brightness:.1f} < {settings.min_brightness})"
        if detail.is_overexposed:
            return f"Image is overexposed (brightness {detail.brightness:.1f} > {settings.max_brightness})"
        if detail.poor_contrast:
            return f"Image has poor contrast ({detail.contrast:.1f} < {settings.min_contrast})"
        if detail.pose_angle > settings.max_pose_angle:
            return f"Head pose too extreme ({detail.pose_angle:.1f}° > {settings.max_pose_angle}° maximum)"
        if detail.score < settings.min_quality_score:
            return f"Overall quality score too low ({detail.score:.1f} < {settings.min_quality_score} minimum)"
        return None
