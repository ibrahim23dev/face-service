"""
Pytest configuration and shared fixtures.

Strategy:
  - The InsightFace model is mocked so tests run without GPU / ONNX
    weights on the CI/test machine.
  - The mock returns realistic shaped data so all service logic is
    exercised end-to-end.
  - A real 112x112 synthetic BGR image is used for image utility tests.
"""

from __future__ import annotations

import io
import json
from typing import List
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_application
from app.core import model_loader


# ------------------------------------------------------------------ #
# Synthetic test images
# ------------------------------------------------------------------ #

def _make_synthetic_face_image(width: int = 640, height: int = 480) -> bytes:
    """
    Create a synthetic BGR face image as JPEG bytes.

    The image contains a flesh-toned circle (face proxy) with
    sufficient brightness, contrast, and texture to pass quality checks.
    """
    img = np.ones((height, width, 3), dtype=np.uint8) * 200  # light-grey background
    # Draw a skin-toned ellipse as a fake face
    cx, cy = width // 2, height // 2
    cv2.ellipse(img, (cx, cy), (100, 130), 0, 0, 360, (180, 140, 120), -1)
    # Add eyes
    cv2.circle(img, (cx - 35, cy - 20), 15, (60, 40, 30), -1)
    cv2.circle(img, (cx + 35, cy - 20), 15, (60, 40, 30), -1)
    # Add noise to simulate real texture
    noise = np.random.randint(0, 25, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)
    # Encode as JPEG bytes
    ok, buf = cv2.imencode(".jpg", img)
    assert ok, "Failed to encode synthetic test image"
    return buf.tobytes()


SYNTHETIC_FACE_BYTES: bytes = _make_synthetic_face_image()


# ------------------------------------------------------------------ #
# Mock InsightFace Face object
# ------------------------------------------------------------------ #

def _make_mock_face(
    det_score: float = 0.98,
    embedding: np.ndarray | None = None,
) -> MagicMock:
    """Return a mock InsightFace Face object with realistic attributes."""
    if embedding is None:
        raw = np.random.randn(512).astype(np.float32)
        embedding = raw / np.linalg.norm(raw)

    face = MagicMock()
    face.det_score = det_score
    face.bbox = np.array([120.0, 80.0, 420.0, 440.0], dtype=np.float32)
    face.kps = np.array(
        [[180.0, 220.0], [300.0, 220.0], [240.0, 290.0], [190.0, 360.0], [290.0, 360.0]],
        dtype=np.float32,
    )
    face.embedding = embedding
    face.pose = np.array([5.0, 3.0, 2.0], dtype=np.float32)  # yaw, pitch, roll
    return face


# ------------------------------------------------------------------ #
# Mock FaceAnalysis model
# ------------------------------------------------------------------ #

@pytest.fixture(scope="session")
def mock_embedding() -> np.ndarray:
    """Fixed 512-dim L2-normalised embedding used across tests."""
    raw = np.random.default_rng(42).standard_normal(512).astype(np.float32)
    return raw / np.linalg.norm(raw)


@pytest.fixture(scope="session")
def mock_model(mock_embedding: np.ndarray) -> MagicMock:
    """Mock FaceAnalysis that returns a single realistic face."""
    model = MagicMock()
    model.get.return_value = [_make_mock_face(embedding=mock_embedding)]
    return model


# ------------------------------------------------------------------ #
# Application + test client
# ------------------------------------------------------------------ #

@pytest.fixture(scope="session")
def test_app(mock_model: MagicMock):
    """
    Create a TestClient with the InsightFace model mocked out.

    Patches:
      - model_loader._model_instance  → mock_model (skip real load)
      - insightface face_align.norm_crop → returns a 112x112 BGR array
    """
    # Pre-inject mock so load_model() is never actually called
    model_loader._model_instance = mock_model
    model_loader._load_time = 1_700_000_000.0

    aligned_face = np.ones((112, 112, 3), dtype=np.uint8) * 150
    noise = np.random.randint(0, 40, aligned_face.shape, dtype=np.uint8)
    aligned_face = cv2.add(aligned_face, noise)

    with patch("insightface.utils.face_align.norm_crop", return_value=aligned_face):
        application = create_application()
        with TestClient(application, raise_server_exceptions=False) as client:
            yield client

    # Cleanup — restore singleton state so other test sessions start clean
    model_loader._model_instance = None
    model_loader._load_time = None


# ------------------------------------------------------------------ #
# Helper builders used by multiple test modules
# ------------------------------------------------------------------ #

def make_image_file(
    content: bytes = SYNTHETIC_FACE_BYTES,
    filename: str = "face.jpg",
    content_type: str = "image/jpeg",
) -> tuple[str, bytes, str]:
    """Return a tuple suitable for httpx/requests multipart upload."""
    return (filename, content, content_type)


def make_stored_embedding(embedding: np.ndarray) -> str:
    """Serialise a numpy embedding to a JSON string."""
    return json.dumps(embedding.tolist())
