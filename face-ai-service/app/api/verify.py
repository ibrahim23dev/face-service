"""
Face Verification Endpoint.

POST /api/v1/faces/verify

Accepts one probe image and a stored 512-dim ArcFace embedding.
Runs the full verification pipeline and returns a match decision with
detailed scores.

Target response time: < 800 ms
"""

from __future__ import annotations

import json

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from insightface.app import FaceAnalysis
from loguru import logger

from app.core.model_loader import get_model
from app.schemas.response import VerifyResponse
from app.services.face_verification import FaceVerificationService
from app.utils.image import (
    validate_content_type,
    validate_image_size,
)

router = APIRouter(prefix="/api/v1/faces", tags=["Face Verification"])


@router.post(
    "/verify",
    response_model=VerifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify a face against a stored embedding",
    description=(
        "Submit one face image and the 512-dimensional ArcFace embedding "
        "that was previously returned by /register. "
        "The service runs face detection, quality validation, liveness detection, "
        "embedding generation, and cosine similarity comparison. "
        "Returns a match decision along with detailed quality and liveness scores.\n\n"
        "**The service never stores the image or the embedding.**"
    ),
    responses={
        200: {"description": "Verification complete — check 'matched' field"},
        400: {"description": "Invalid image or embedding format"},
        413: {"description": "Image exceeds size limit"},
        415: {"description": "Unsupported image format"},
        422: {"description": "No face, multiple faces, poor quality, or spoof detected"},
        503: {"description": "Model inference error"},
    },
)
async def verify_face(
    image: UploadFile = File(
        ...,
        description="Single face image (JPEG / PNG / WebP / BMP)",
    ),
    stored_embedding: str = Form(
        ...,
        description=(
            "JSON-encoded array of 512 floats — the embedding returned by "
            "the /register endpoint."
        ),
        examples=['[0.012, -0.045, ...]'],
    ),
    model: FaceAnalysis = Depends(get_model),
) -> VerifyResponse:
    """
    Full verification pipeline:

      1. Validate content-type + image size
      2. Parse + validate stored embedding (must be 512-dim JSON array)
      3. Decode probe image
      4. Detect face (SCRFD) — assert exactly one face
      5. Quality gate
      6. Align face
      7. Liveness check — reject if spoof
      8. Generate ArcFace embedding
      9. Cosine similarity vs stored embedding
      10. Return VerifyResponse
    """
    # ------------------------------------------------------------------ #
    # Step 1 — validate image metadata
    # ------------------------------------------------------------------ #
    validate_content_type(image.content_type)
    raw_bytes = await image.read()
    validate_image_size(raw_bytes)
    await image.close()

    # ------------------------------------------------------------------ #
    # Step 2 — parse + validate stored embedding
    # ------------------------------------------------------------------ #
    try:
        embedding_list = json.loads(stored_embedding)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"stored_embedding is not valid JSON: {exc}. "
            "Expected a JSON array of 512 floating-point numbers."
        ) from exc

    if not isinstance(embedding_list, list):
        raise ValueError("stored_embedding must be a JSON array.")

    if len(embedding_list) != 512:
        raise ValueError(
            f"stored_embedding must contain exactly 512 values, got {len(embedding_list)}."
        )

    # ------------------------------------------------------------------ #
    # Step 3-10 — delegate to service
    # ------------------------------------------------------------------ #
    service = FaceVerificationService(model)
    result = service.verify(
        image_bytes=raw_bytes,
        stored_embedding=embedding_list,
    )

    return result
