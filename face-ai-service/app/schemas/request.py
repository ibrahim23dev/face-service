"""
Pydantic v2 Request Schemas.

All inputs to the API are validated through these models before
reaching the service layer.
"""

from __future__ import annotations

from typing import List

from fastapi import UploadFile
from pydantic import BaseModel, Field, field_validator


class RegisterFaceRequest(BaseModel):
    """
    Schema for /api/v1/faces/register.

    NOTE: This is used for documentation / OpenAPI only.
    The actual multipart parsing is handled directly by FastAPI's
    File() / UploadFile dependency because Pydantic cannot natively
    parse multipart files.
    """

    employee_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique identifier for the employee (opaque string — service does not store it)",
        examples=["emp-001"],
    )


class VerifyFaceRequest(BaseModel):
    """
    Schema for /api/v1/faces/verify.

    The caller supplies:
      - One face image (multipart file)
      - The stored embedding (JSON array of 512 floats) previously returned
        by the register endpoint
    """

    stored_embedding: List[float] = Field(
        ...,
        min_length=512,
        max_length=512,
        description="512-dimensional L2-normalised ArcFace embedding from registration",
    )

    @field_validator("stored_embedding")
    @classmethod
    def validate_embedding_length(cls, v: List[float]) -> List[float]:
        if len(v) != 512:
            raise ValueError(
                f"stored_embedding must contain exactly 512 values, got {len(v)}"
            )
        return v
