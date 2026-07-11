"""
Face Verification Service.

Orchestrates the full single-image verification pipeline:

  1. Decode + validate image
  2. Detect faces (SCRFD)
  3. Assert exactly one face
  4. Quality gate
  5. Liveness / anti-spoofing
  6. Align face
  7. Generate + normalise embedding
  8. Cosine similarity against stored embedding
  9. Return structured result

This service coordinates the other services and is the single
entry-point for the /api/v1/faces/verify endpoint.
"""

from __future__ import annotations

import time
from typing import List

import numpy as np
from insightface.app import FaceAnalysis
from loguru import logger

from app.config.settings import get_settings
from app.schemas.response import VerifyResponse
from app.services.face_alignment import FaceAlignmentService
from app.services.face_detector import FaceDetectorService
from app.services.face_embedding import FaceEmbeddingService
from app.services.liveness import LivenessService
from app.services.quality import FaceQualityService
from app.utils.image import decode_image_bytes, validate_image_resolution
from app.utils.similarity import is_match

settings = get_settings()


class FaceVerificationService:
    """
    End-to-end face verification pipeline.
    """

    def __init__(self, model: FaceAnalysis) -> None:
        self._detector = FaceDetectorService(model)
        self._aligner = FaceAlignmentService()
        self._embedder = FaceEmbeddingService(model)
        self._quality_svc = FaceQualityService()
        self._liveness_svc = LivenessService()

    def verify(
        self,
        image_bytes: bytes,
        stored_embedding: List[float],
    ) -> VerifyResponse:
        """
        Run full verification pipeline on a single probe image.

        Args:
            image_bytes:      Raw bytes of the uploaded probe image.
            stored_embedding: 512-dim ArcFace embedding from registration.

        Returns:
            VerifyResponse with match decision, scores, quality, and liveness.

        Raises:
            ValueError: For validation failures (no face, multiple faces, poor quality, spoof).
            RuntimeError: For model inference failures.
        """
        t_start = time.perf_counter()

        # ------------------------------------------------------------------ #
        # Step 1 – Decode image
        # ------------------------------------------------------------------ #
        img = decode_image_bytes(image_bytes)
        validate_image_resolution(img)

        # ------------------------------------------------------------------ #
        # Step 2 – Detect faces
        # ------------------------------------------------------------------ #
        detection = self._detector.detect(img)
        self._detector.assert_single_face(detection)
        face = self._detector.get_primary_face(detection)

        # ------------------------------------------------------------------ #
        # Step 3 – Quality check
        # ------------------------------------------------------------------ #
        quality = self._quality_svc.evaluate(img, face, detection.num_faces)
        rejection_reason = self._quality_svc.get_rejection_reason(quality)
        if rejection_reason:
            raise ValueError(f"Image quality insufficient: {rejection_reason}")

        # ------------------------------------------------------------------ #
        # Step 4 – Align face
        # ------------------------------------------------------------------ #
        aligned = self._aligner.align(img, face)

        # ------------------------------------------------------------------ #
        # Step 5 – Liveness detection
        # ------------------------------------------------------------------ #
        liveness = self._liveness_svc.check(
            aligned_face=aligned,
            det_score=float(face.det_score),
        )
        if not liveness.is_live:
            raise ValueError(
                f"Liveness check failed — possible presentation attack detected "
                f"(score {liveness.score:.3f} < threshold {settings.liveness_threshold})."
            )

        # ------------------------------------------------------------------ #
        # Step 6 – Generate embedding
        # ------------------------------------------------------------------ #
        probe_embedding = self._embedder.generate(face)
        gallery_embedding = self._embedder.from_list(stored_embedding)

        # ------------------------------------------------------------------ #
        # Step 7 – Cosine similarity
        # ------------------------------------------------------------------ #
        matched, similarity, distance = is_match(probe_embedding, gallery_embedding)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        logger.bind(
            matched=matched,
            similarity_score=round(similarity, 4),
            distance=round(distance, 4),
            quality_score=quality.score,
            liveness_score=liveness.score,
            processing_time_ms=round(elapsed_ms, 2),
            threshold=settings.face_match_threshold,
            num_faces=detection.num_faces,
        ).info("Face verification complete")

        return VerifyResponse(
            matched=matched,
            similarity_score=round(similarity, 6),
            distance=round(distance, 6),
            threshold_used=settings.face_match_threshold,
            quality=quality,
            liveness=liveness,
            detected_faces=detection.num_faces,
            processing_time_ms=round(elapsed_ms, 2),
        )
