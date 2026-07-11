"""
Face Alignment Service.

Aligns a detected face to a canonical 112x112 view using the 5-point
facial landmarks provided by InsightFace (eye centres, nose tip,
mouth corners).

Alignment is a prerequisite for accurate ArcFace embedding generation
because ArcFace was trained on aligned faces.

Design:
  - Uses insightface.utils.face_align.norm_crop for landmark-based
    affine warping — the same normalization used during model training.
  - Stateless — no state beyond the injected settings.
  - Never writes aligned images to disk.
"""

from __future__ import annotations

import numpy as np
from insightface.utils import face_align
from loguru import logger


# ArcFace canonical output resolution
ALIGNED_SIZE = 112


class FaceAlignmentService:
    """
    Produces aligned 112x112 face crops from raw images + landmarks.
    """

    def align(
        self,
        img: np.ndarray,
        face,
        output_size: int = ALIGNED_SIZE,
    ) -> np.ndarray:
        """
        Warp the face region to a canonical frontal view.

        Uses the 5-point landmarks from the InsightFace Face object to
        compute an affine transform that maps the detected landmarks to
        the ArcFace reference positions.

        Args:
            img:         Full BGR image.
            face:        InsightFace Face object (must have .kps attribute).
            output_size: Output image resolution (default 112 px).

        Returns:
            Aligned BGR face crop of shape (output_size, output_size, 3).

        Raises:
            ValueError: If the face object has no landmarks.
            RuntimeError: If alignment fails.
        """
        if face.kps is None:
            raise ValueError(
                "Face object has no 5-point landmarks (kps). "
                "Ensure the model pack supports landmark detection."
            )

        try:
            aligned = face_align.norm_crop(img, landmark=face.kps, image_size=output_size)
        except Exception as exc:
            logger.bind(error=str(exc)).error("Face alignment error")
            raise RuntimeError(f"Face alignment failed: {exc}") from exc

        if aligned is None or aligned.size == 0:
            raise RuntimeError("Face alignment produced an empty output.")

        logger.bind(output_size=output_size).debug("Face alignment complete")
        return aligned

    def align_batch(
        self,
        img: np.ndarray,
        faces: list,
        output_size: int = ALIGNED_SIZE,
    ) -> list[np.ndarray]:
        """
        Align multiple faces from the same image.

        Args:
            img:         Full BGR image.
            faces:       List of InsightFace Face objects.
            output_size: Output resolution.

        Returns:
            List of aligned face crops in the same order as the input faces.
        """
        return [self.align(img, face, output_size) for face in faces]
