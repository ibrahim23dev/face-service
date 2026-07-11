"""
Application configuration — driven entirely from environment variables.
Pydantic-Settings v2 reads from .env automatically.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Central configuration object.
    Every attribute maps 1-to-1 with a variable in .env / .env.example.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Application
    # ------------------------------------------------------------------ #
    app_name: str = Field("face-ai-service", description="Service name")
    app_version: str = Field("1.0.0", description="Semantic version")
    app_env: str = Field("production", description="development | production")
    debug: bool = Field(False, description="Enable debug mode")

    # ------------------------------------------------------------------ #
    # Server
    # ------------------------------------------------------------------ #
    host: str = Field("0.0.0.0", description="Bind host")
    port: int = Field(8000, description="Bind port")
    workers: int = Field(1, description="Uvicorn worker count")

    # ------------------------------------------------------------------ #
    # InsightFace Model
    # ------------------------------------------------------------------ #
    insightface_model_pack: str = Field(
        "buffalo_l",
        description="InsightFace model pack name",
    )
    insightface_model_dir: str = Field(
        "./models",
        description="Directory for InsightFace model cache",
    )
    insightface_ctx_id: int = Field(
        0,
        description="ONNX context device id (0=CPU, GPU id for CUDA)",
    )

    # ------------------------------------------------------------------ #
    # Face Detection
    # ------------------------------------------------------------------ #
    face_detection_threshold: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="SCRFD detection confidence threshold",
    )
    face_detection_size: int = Field(
        640,
        description="Detector input image size (px)",
    )

    # ------------------------------------------------------------------ #
    # Face Quality
    # ------------------------------------------------------------------ #
    min_face_size: int = Field(80, description="Minimum face bounding box size (px)")
    max_pose_angle: float = Field(
        30.0,
        description="Maximum acceptable head pose angle (degrees)",
    )
    blur_threshold: float = Field(
        100.0,
        description="Laplacian variance — below this = blurry",
    )
    min_brightness: int = Field(40, ge=0, le=255, description="Min pixel brightness")
    max_brightness: int = Field(220, ge=0, le=255, description="Max pixel brightness")
    min_contrast: float = Field(30.0, description="Minimum RMS contrast")
    min_image_width: int = Field(224, description="Minimum image width (px)")
    min_image_height: int = Field(224, description="Minimum image height (px)")
    min_quality_score: float = Field(
        60.0,
        ge=0.0,
        le=100.0,
        description="Minimum acceptable quality score (0-100)",
    )

    # ------------------------------------------------------------------ #
    # Face Matching
    # ------------------------------------------------------------------ #
    face_match_threshold: float = Field(
        0.80,
        ge=0.0,
        le=1.0,
        description="Cosine similarity threshold for face matching",
    )

    # ------------------------------------------------------------------ #
    # Liveness Detection
    # ------------------------------------------------------------------ #
    liveness_threshold: float = Field(
        0.70,
        ge=0.0,
        le=1.0,
        description="Liveness score below this = spoof detected",
    )
    liveness_texture_grad_threshold: float = Field(
        5.0,
        description="Gradient variance threshold for texture-based liveness",
    )

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #
    min_register_images: int = Field(5, description="Minimum images for registration")
    max_register_images: int = Field(10, description="Maximum images for registration")

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    log_level: str = Field("INFO", description="Log level")
    log_format: str = Field("json", description="json | text")

    # ------------------------------------------------------------------ #
    # CORS
    # ------------------------------------------------------------------ #
    allowed_origins: str = Field("*", description="Comma-separated allowed origins")

    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated CORS origins into a list."""
        if self.allowed_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    # ------------------------------------------------------------------ #
    # Request limits
    # ------------------------------------------------------------------ #
    max_image_size_mb: int = Field(10, description="Maximum accepted image size (MB)")
    request_timeout_seconds: int = Field(30, description="Request timeout in seconds")

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}")
        return upper

    @field_validator("app_env")
    @classmethod
    def validate_env(cls, v: str) -> str:
        allowed = {"development", "production"}
        lower = v.lower()
        if lower not in allowed:
            raise ValueError(f"app_env must be one of {allowed}")
        return lower


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached singleton Settings instance.
    Using lru_cache ensures the .env file is read exactly once.
    """
    return Settings()
