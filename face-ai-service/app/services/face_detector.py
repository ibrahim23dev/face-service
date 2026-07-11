"""
Face Detector Service.

Wraps InsightFace's SCRFD (Sample and Computation Redistribution for
Face Detection) to detect all faces in an image and return their
bounding boxes and 5-point landmarks.

Design:
  - Stateless — the FaceAnalysis model is injected, not stored.
  - No image data is written to disk or logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from insightface.app import FaceAnalysis
from loguru import logger

from app.config.settings import get_settings
from app.utils.image import resize_for_detection

settings = get_settings()


@dataclass
class FaceDetectionResult:
    """Result of detecting faces in a single image."""

    num_faces: int
    faces: list  # raw insightface Face objects
    image_shape: tuple  # (H, W, C)


class FaceDetectorService:
    """
    Detects faces using InsightFace's SCRFD detector.

    The model is injected at construction time so the class remains
    easily testable with mock models.
    """

    def __init__(self, model: FaceAnalysis) -> None:
        self._model = model

    def detect(self, img: np.ndarray) -> FaceDetectionResult:
        """
        Run face detection on a BGR image.

        Args:
            img: HxWxC BGR numpy array.

        Returns:
            FaceDetectionResult containing the list of detected Face objects.

        Raises:
            RuntimeError: If the model inference fails.
        """
        resized = resize_for_detection(img)
        try:
            faces = self._model.get(resized)
        except Exception as exc:
            logger.bind(error=str(exc)).error("Face detection inference error")
            raise RuntimeError(f"Face detection failed: {exc}") from exc

        result = FaceDetectionResult(
            num_faces=len(faces),
            faces=faces,
            image_shape=img.shape,
        )

        logger.bind(
            num_faces=result.num_faces,
            image_shape=img.shape,
        ).debug("Face detection complete")
        return result

    def assert_single_face(self, result: FaceDetectionResult) -> None:
        """
        Validate that exactly one face was detected.

        Args:
            result: FaceDetectionResult from detect().

        Raises:
            ValueError: If 0 or >1 faces are found.
        """
        if result.num_faces == 0:
            raise ValueError(
                "No face detected in the image. "
                "Ensure the face is clearly visible and well-lit."
            )
        if result.num_faces > 1:
            raise ValueError(
                f"Multiple faces detected ({result.num_faces}). "
                "Please submit an image with exactly one face."
            )

    def get_primary_face(self, result: FaceDetectionResult):
        """
        Return the face with the highest detection confidence.

        Args:
            result: FaceDetectionResult from detect().

        Returns:
            The insightface Face object with the highest det_score.

        Raises:
            ValueError: If no faces were detected.
        """
        if result.num_faces == 0:
            raise ValueError("No faces available to select.")
        return max(result.faces, key=lambda f: float(f.det_score))
