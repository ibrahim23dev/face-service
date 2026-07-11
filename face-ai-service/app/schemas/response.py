"""
Pydantic v2 Response Schemas.

Every endpoint returns one of these models so that the NestJS
consumer has a fully-typed, consistent contract.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ------------------------------------------------------------------ #
# Shared sub-models
# ------------------------------------------------------------------ #


class QualityDetail(BaseModel):
    """Detailed quality breakdown for a single image."""

    score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Composite quality score (0-100)",
    )
    blur_score: float = Field(..., description="Laplacian variance (higher = sharper)")
    brightness: float = Field(..., description="Mean pixel brightness (0-255)")
    contrast: float = Field(..., description="RMS contrast")
    face_size: int = Field(..., description="Minimum bounding box dimension (px)")
    pose_angle: float = Field(..., description="Estimated head pose angle (degrees)")
    is_blurry: bool
    is_too_dark: bool
    is_overexposed: bool
    has_single_face: bool
    face_too_small: bool
    poor_contrast: bool
    passed: bool = Field(..., description="True if all quality gates passed")


class LivenessDetail(BaseModel):
    """Anti-spoofing / liveness result."""

    score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Liveness score (1.0 = definitely live)",
    )
    is_live: bool = Field(..., description="True if liveness score >= threshold")
    method: str = Field(
        "passive_texture_analysis",
        description="Liveness detection method used",
    )


class BoundingBox(BaseModel):
    """Face bounding box in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = Field(..., ge=0.0, le=1.0)


class DetectedFace(BaseModel):
    """Single detected face metadata."""

    bbox: BoundingBox
    landmarks: Optional[List[List[float]]] = Field(
        None,
        description="5-point facial landmarks [[x,y], ...]",
    )


# ------------------------------------------------------------------ #
# Health
# ------------------------------------------------------------------ #


class HealthStatus(str, Enum):
    healthy = "healthy"
    degraded = "degraded"
    unhealthy = "unhealthy"


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: HealthStatus
    service: str
    version: str
    model: str
    uptime_seconds: float
    model_loaded: bool
    environment: str


# ------------------------------------------------------------------ #
# Register
# ------------------------------------------------------------------ #


class ImageProcessingResult(BaseModel):
    """Per-image processing result during registration."""

    index: int = Field(..., description="0-based image index in the submitted batch")
    filename: str
    quality: QualityDetail
    liveness: LivenessDetail
    accepted: bool
    rejection_reason: Optional[str] = None


class RegisterResponse(BaseModel):
    """Response for POST /api/v1/faces/register."""

    employeeCode: str = Field(
        ...,
        description="Echoed back from the request (opaque — service does not store it)",
    )
    embedding: List[float] = Field(
        ...,
        min_length=512,
        max_length=512,
        description="512-dimensional L2-normalised ArcFace embedding (average of accepted images)",
    )
    algorithm: str = Field(
        "ArcFace-Buffalo_L",
        description="Embedding algorithm identifier",
    )
    embedding_dimension: int = Field(512, description="Embedding vector length")
    images_submitted: int
    images_accepted: int
    images_rejected: int
    per_image_results: List[ImageProcessingResult]
    average_quality_score: float
    average_liveness_score: float
    processing_time_ms: float


# ------------------------------------------------------------------ #
# Verify
# ------------------------------------------------------------------ #


class VerifyResponse(BaseModel):
    """Response for POST /api/v1/faces/verify."""

    matched: bool = Field(
        ...,
        description="True if cosine similarity >= FACE_MATCH_THRESHOLD",
    )
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Cosine similarity between probe and stored embedding",
    )
    distance: float = Field(
        ...,
        ge=0.0,
        description="Cosine distance (1 - similarity)",
    )
    threshold_used: float = Field(
        ...,
        description="FACE_MATCH_THRESHOLD value applied",
    )
    quality: QualityDetail
    liveness: LivenessDetail
    detected_faces: int
    processing_time_ms: float


# ------------------------------------------------------------------ #
# Error
# ------------------------------------------------------------------ #


class ErrorResponse(BaseModel):
    """Standard error envelope returned for all 4xx / 5xx responses."""

    error: str = Field(..., description="Short error code / category")
    detail: str = Field(..., description="Human-readable error message")
    request_id: Optional[str] = Field(
        None,
        description="UUID of the request for tracing",
    )
    status_code: int
