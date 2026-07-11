"""
Tests for POST /api/v1/faces/verify endpoint.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import SYNTHETIC_FACE_BYTES


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _make_embedding_json(embedding: np.ndarray) -> str:
    return json.dumps(embedding.tolist())


def _post_verify(
    client: TestClient,
    stored_embedding: np.ndarray,
    image_bytes: bytes = SYNTHETIC_FACE_BYTES,
    content_type: str = "image/jpeg",
    filename: str = "probe.jpg",
):
    files = {"image": (filename, io.BytesIO(image_bytes), content_type)}
    data = {"stored_embedding": _make_embedding_json(stored_embedding)}
    return client.post("/api/v1/faces/verify", files=files, data=data)


# ------------------------------------------------------------------ #
# Happy-path tests
# ------------------------------------------------------------------ #

class TestVerifyHappyPath:

    def test_verify_returns_200(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        response = _post_verify(test_app, mock_embedding)
        assert response.status_code == 200, response.text

    def test_verify_response_has_matched_field(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        response = _post_verify(test_app, mock_embedding)
        assert "matched" in response.json()

    def test_verify_matched_is_bool(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        assert isinstance(body["matched"], bool)

    def test_verify_similarity_score_range(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        score = body["similarity_score"]
        assert 0.0 <= score <= 1.0

    def test_verify_distance_non_negative(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        assert body["distance"] >= 0.0

    def test_verify_threshold_used_present(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        assert "threshold_used" in body
        assert isinstance(body["threshold_used"], float)

    def test_verify_quality_block_present(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        assert "quality" in body
        quality = body["quality"]
        for field in ("score", "blur_score", "brightness", "contrast", "passed"):
            assert field in quality, f"Missing quality field: {field}"

    def test_verify_liveness_block_present(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        assert "liveness" in body
        liveness = body["liveness"]
        for field in ("score", "is_live", "method"):
            assert field in liveness, f"Missing liveness field: {field}"

    def test_verify_processing_time_positive(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        assert body["processing_time_ms"] > 0

    def test_verify_same_embedding_high_similarity(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        """
        The mock model always returns the same embedding, so comparing
        it to itself should yield similarity ≈ 1.0.
        """
        body = _post_verify(test_app, mock_embedding).json()
        assert body["similarity_score"] > 0.95, (
            f"Expected high similarity for identical embeddings, "
            f"got {body['similarity_score']}"
        )

    def test_verify_different_embedding_lower_similarity(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        """
        A random orthogonal embedding should yield lower similarity.
        """
        # Create an orthogonal vector to mock_embedding
        random_emb = np.random.default_rng(999).standard_normal(512).astype(np.float32)
        # Make truly orthogonal via Gram-Schmidt
        random_emb -= random_emb.dot(mock_embedding) * mock_embedding
        random_emb = random_emb / np.linalg.norm(random_emb)

        body = _post_verify(test_app, random_emb).json()
        assert body["similarity_score"] < 0.5, (
            f"Expected low similarity for orthogonal embeddings, "
            f"got {body['similarity_score']}"
        )

    def test_verify_distance_equals_one_minus_similarity(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        expected_distance = round(1.0 - body["similarity_score"], 4)
        actual_distance = round(body["distance"], 4)
        assert abs(expected_distance - actual_distance) < 0.01

    def test_verify_request_id_echoed(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        files = {"image": ("probe.jpg", io.BytesIO(SYNTHETIC_FACE_BYTES), "image/jpeg")}
        data = {"stored_embedding": _make_embedding_json(mock_embedding)}
        response = test_app.post(
            "/api/v1/faces/verify",
            files=files,
            data=data,
            headers={"X-Request-ID": "verify-trace-xyz"},
        )
        assert response.headers.get("X-Request-ID") == "verify-trace-xyz"

    def test_verify_content_type_json(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        response = _post_verify(test_app, mock_embedding)
        assert "application/json" in response.headers.get("content-type", "")


# ------------------------------------------------------------------ #
# Validation / error tests
# ------------------------------------------------------------------ #

class TestVerifyValidation:

    def test_verify_missing_image_rejected(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        data = {"stored_embedding": _make_embedding_json(mock_embedding)}
        response = test_app.post("/api/v1/faces/verify", data=data)
        assert response.status_code == 422

    def test_verify_missing_embedding_rejected(self, test_app: TestClient) -> None:
        files = {"image": ("probe.jpg", io.BytesIO(SYNTHETIC_FACE_BYTES), "image/jpeg")}
        response = test_app.post("/api/v1/faces/verify", files=files)
        assert response.status_code == 422

    def test_verify_wrong_embedding_dimension_rejected(
        self, test_app: TestClient
    ) -> None:
        """A 256-dim embedding (wrong size) must be rejected."""
        bad_embedding = np.zeros(256, dtype=np.float32).tolist()
        files = {"image": ("probe.jpg", io.BytesIO(SYNTHETIC_FACE_BYTES), "image/jpeg")}
        data = {"stored_embedding": json.dumps(bad_embedding)}
        response = test_app.post("/api/v1/faces/verify", files=files, data=data)
        assert response.status_code in (400, 422)

    def test_verify_non_json_embedding_rejected(self, test_app: TestClient) -> None:
        """Non-JSON stored_embedding must return 400 or 422."""
        files = {"image": ("probe.jpg", io.BytesIO(SYNTHETIC_FACE_BYTES), "image/jpeg")}
        data = {"stored_embedding": "not-valid-json!!!"}
        response = test_app.post("/api/v1/faces/verify", files=files, data=data)
        assert response.status_code in (400, 422)

    def test_verify_corrupt_image_rejected(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        """Corrupt image bytes must return 400."""
        response = _post_verify(
            test_app,
            mock_embedding,
            image_bytes=b"NOTANIMAGE\x00\x01",
        )
        assert response.status_code in (400, 422)

    def test_verify_unsupported_format_rejected(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        """PDF content type must return 415."""
        response = _post_verify(
            test_app,
            mock_embedding,
            content_type="application/pdf",
        )
        assert response.status_code in (415, 422)

    def test_verify_error_response_structure(
        self, test_app: TestClient
    ) -> None:
        """Error responses must follow the standard error envelope."""
        files = {"image": ("probe.jpg", io.BytesIO(b"bad"), "image/jpeg")}
        data = {"stored_embedding": json.dumps([0.0] * 256)}  # wrong dim
        response = test_app.post("/api/v1/faces/verify", files=files, data=data)
        body = response.json()
        for field in ("error", "detail", "status_code"):
            assert field in body, f"Missing error field '{field}'"

    def test_verify_detected_faces_in_response(
        self, test_app: TestClient, mock_embedding: np.ndarray
    ) -> None:
        body = _post_verify(test_app, mock_embedding).json()
        assert "detected_faces" in body
        assert isinstance(body["detected_faces"], int)
