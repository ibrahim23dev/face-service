"""
Face Registration Endpoint.

POST /api/v1/faces/register

Accepts 5–10 face images, validates quality and liveness for each,
generates ArcFace embeddings, and returns a single averaged embedding
that the NestJS backend can store for later verification.

Security:
  - Images are processed entirely in memory.
  - No images or embeddings are ever written to disk or logged.
  - The service is stateless — it does not store any data.
"""

from __future__ import annotations

import time
from typing import List

import numpy as np
from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from insightface.app import FaceAnalysis
from loguru import logger

from app.config.settings import get_settings
from app.core.model_loader import get_model
from app.schemas.response import (
    ImageProcessingResult,
    RegisterResponse,
)
from app.services.face_alignment import FaceAlignmentService
from app.services.face_detector import FaceDetectorService
from app.services.face_embedding import FaceEmbeddingService
from app.services.liveness import LivenessService
from app.services.quality import FaceQualityService
from app.utils.image import (
    decode_image_bytes,
    validate_content_type,
    validate_image_resolution,
    validate_image_size,
)
from app.utils.similarity import average_embeddings

settings = get_settings()

router = APIRouter(prefix="/api/v1/faces", tags=["Face Registration"])


@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_200_OK,
    summary="Register a face",
    description=(
        "Submit 5–10 face images for a single person. "
        "Each image is independently validated for quality and liveness. "
        "Accepted images are used to generate a single 512-dimensional ArcFace "
        "embedding that represents this person's face. "
        "The returned embedding should be stored by the NestJS backend and "
        "submitted to /verify for subsequent authentication."
    ),
    responses={
        200: {"description": "Registration successful"},
        400: {"description": "Invalid image format or resolution"},
        413: {"description": "One or more images exceed the size limit"},
        415: {"description": "Unsupported image format"},
        422: {"description": "Validation failed — see detail"},
    },
)
async def register_face(
    employeeCode: str = Form(
        ...,
        description="Unique employee identifier (opaque — service does not store it)",
        examples=["EHO-1031"],
    ),
    images: List[UploadFile] = File(
        ...,
        description="5 to 10 face images (JPEG / PNG / WebP / BMP)",
    ),
    model: FaceAnalysis = Depends(get_model),
) -> RegisterResponse:
    """
    Full registration pipeline:

      For each image:
        1. Validate content-type + size
        2. Decode bytes → BGR array
        3. Validate resolution
        4. Detect faces (SCRFD) — reject if ≠ 1 face
        5. Quality gate — reject if below threshold
        6. Align face (5-point landmark warp)
        7. Liveness check — reject if spoof detected
        8. Generate + normalise ArcFace embedding

      After all images:
        9. Require ≥ 1 accepted image
        10. Average + normalise embeddings
        11. Return RegisterResponse
    """
    t_start = time.perf_counter()

    # ------------------------------------------------------------------ #
    # Validate image count
    # ------------------------------------------------------------------ #
    num_images = len(images)
    if num_images < settings.min_register_images:
        raise ValueError(
            f"Too few images: {num_images} submitted, "
            f"minimum required is {settings.min_register_images}."
        )
    if num_images > settings.max_register_images:
        raise ValueError(
            f"Too many images: {num_images} submitted, "
            f"maximum allowed is {settings.max_register_images}."
        )

    # ------------------------------------------------------------------ #
    # Initialise services (injected model)
    # ------------------------------------------------------------------ #
    detector = FaceDetectorService(model)
    aligner = FaceAlignmentService()
    embedder = FaceEmbeddingService(model)
    quality_svc = FaceQualityService()
    liveness_svc = LivenessService()

    accepted_embeddings: List[np.ndarray] = []
    per_image_results: List[ImageProcessingResult] = []

    # ------------------------------------------------------------------ #
    # Process each image
    # ------------------------------------------------------------------ #
    for idx, upload in enumerate(images):
        filename = upload.filename or f"image_{idx}"
        rejection_reason: str | None = None
        accepted = False

        try:
            # Step 1 — validate content type
            validate_content_type(upload.content_type)

            # Step 2 — read bytes
            raw_bytes = await upload.read()
            validate_image_size(raw_bytes)

            # Step 3 — decode
            img = decode_image_bytes(raw_bytes)
            validate_image_resolution(img)

            # Step 4 — detect faces
            detection = detector.detect(img)
            detector.assert_single_face(detection)
            face = detector.get_primary_face(detection)

            # Step 5 — quality
            quality = quality_svc.evaluate(img, face, detection.num_faces)
            rejection = quality_svc.get_rejection_reason(quality)
            if rejection:
                raise ValueError(rejection)

            # Step 6 — align
            aligned = aligner.align(img, face)

            # Step 7 — liveness
            liveness = liveness_svc.check(aligned, float(face.det_score))
            if not liveness.is_live:
                raise ValueError(
                    f"Liveness check failed (score {liveness.score:.3f})"
                )

            # Step 8 — embedding
            embedding = embedder.generate(face)
            accepted_embeddings.append(embedding)
            accepted = True

        except (ValueError, RuntimeError) as exc:
            rejection_reason = str(exc)
            # Use dummy quality/liveness for rejected images
            quality = _make_empty_quality()
            liveness = _make_empty_liveness()
            logger.bind(
                index=idx,
                filename=filename,
                reason=rejection_reason,
            ).warning("Image rejected during registration")

        finally:
            # Explicitly release the file handle
            await upload.close()

        per_image_results.append(
            ImageProcessingResult(
                index=idx,
                filename=filename,
                quality=quality,
                liveness=liveness,
                accepted=accepted,
                rejection_reason=rejection_reason,
            )
        )

    # ------------------------------------------------------------------ #
    # Require at least one accepted image
    # ------------------------------------------------------------------ #
    if not accepted_embeddings:
        raise ValueError(
            "No images passed all quality and liveness checks. "
            "Please resubmit with better-quality, unobstructed face images."
        )

    # ------------------------------------------------------------------ #
    # Average + normalise embeddings
    # ------------------------------------------------------------------ #
    final_embedding = average_embeddings(accepted_embeddings)

    # ------------------------------------------------------------------ #
    # Compute aggregate stats (only from accepted images)
    # ------------------------------------------------------------------ #
    accepted_results = [r for r in per_image_results if r.accepted]
    avg_quality = sum(r.quality.score for r in accepted_results) / len(accepted_results)
    avg_liveness = sum(r.liveness.score for r in accepted_results) / len(accepted_results)

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    logger.bind(
        employeeCode=employeeCode,
        images_submitted=num_images,
        images_accepted=len(accepted_embeddings),
        images_rejected=num_images - len(accepted_embeddings),
        avg_quality_score=round(avg_quality, 2),
        avg_liveness_score=round(avg_liveness, 4),
        processing_time_ms=round(elapsed_ms, 2),
    ).info("Face registration complete")

    return RegisterResponse(
        employeeCode=employeeCode,
        embedding=embedder.to_list(final_embedding),
        algorithm="ArcFace-Buffalo_L",
        embedding_dimension=512,
        images_submitted=num_images,
        images_accepted=len(accepted_embeddings),
        images_rejected=num_images - len(accepted_embeddings),
        per_image_results=per_image_results,
        average_quality_score=round(avg_quality, 2),
        average_liveness_score=round(avg_liveness, 4),
        processing_time_ms=round(elapsed_ms, 2),
    )


# ------------------------------------------------------------------ #
# Helpers — produce minimal dummy objects for rejected images
# ------------------------------------------------------------------ #

def _make_empty_quality():
    from app.schemas.response import QualityDetail
    return QualityDetail(
        score=0.0,
        blur_score=0.0,
        brightness=0.0,
        contrast=0.0,
        face_size=0,
        pose_angle=0.0,
        is_blurry=True,
        is_too_dark=False,
        is_overexposed=False,
        has_single_face=False,
        face_too_small=True,
        poor_contrast=False,
        passed=False,
    )


def _make_empty_liveness():
    from app.schemas.response import LivenessDetail
    return LivenessDetail(
        score=0.0,
        is_live=False,
        method="passive_texture_analysis",
    )
