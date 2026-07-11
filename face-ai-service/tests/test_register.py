"""
Tests for POST /api/v1/faces/register endpoint.
"""

from __future__ import annotations

import io
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.conftest import SYNTHETIC_FACE_BYTES, make_image_file


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _build_multipart_files(count: int, image_bytes: bytes = SYNTHETIC_FACE_BYTES):
    """Build the 'images' multipart field for httpx."""
    return [
        ("images", (f"face_{i}.jpg", io.BytesIO(image_bytes), "image/jpeg"))
        for i in range(count)
    ]


def _post_register(
    client: TestClient,
    employee_id: str = "emp-001",
    image_count: int = 5,
    image_bytes: bytes = SYNTHETIC_FACE_BYTES,
):
    files = _build_multipart_files(image_count, image_bytes)
    data = {"employee_id": employee_id}
    return client.post("/api/v1/faces/register", data=data, files=files)


# ------------------------------------------------------------------ #
# Happy-path tests
# ------------------------------------------------------------------ #

class TestRegisterHappyPath:

    def test_register_returns_200(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        assert response.status_code == 200, response.text

    def test_register_response_has_embedding(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        body = response.json()
        assert "embedding" in body
        assert isinstance(body["embedding"], list)

    def test_register_embedding_dimension_512(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        embedding = response.json()["embedding"]
        assert len(embedding) == 512, f"Expected 512 dims, got {len(embedding)}"

    def test_register_embedding_normalised(self, test_app: TestClient) -> None:
        """L2 norm of returned embedding must be ≈ 1.0."""
        response = _post_register(test_app)
        embedding = np.array(response.json()["embedding"], dtype=np.float32)
        norm = float(np.linalg.norm(embedding))
        assert abs(norm - 1.0) < 0.01, f"Embedding norm {norm} is not ≈ 1.0"

    def test_register_algorithm_field(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        assert response.json()["algorithm"] == "ArcFace-Buffalo_L"

    def test_register_embedding_dimension_field(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        assert response.json()["embedding_dimension"] == 512

    def test_register_employee_id_echoed(self, test_app: TestClient) -> None:
        eid = "employee-XYZ-999"
        response = _post_register(test_app, employee_id=eid)
        assert response.json()["employee_id"] == eid

    def test_register_images_submitted_count(self, test_app: TestClient) -> None:
        response = _post_register(test_app, image_count=6)
        assert response.json()["images_submitted"] == 6

    def test_register_per_image_results_count(self, test_app: TestClient) -> None:
        response = _post_register(test_app, image_count=5)
        results = response.json()["per_image_results"]
        assert len(results) == 5

    def test_register_processing_time_positive(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        assert response.json()["processing_time_ms"] > 0

    def test_register_average_quality_score_range(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        score = response.json()["average_quality_score"]
        assert 0.0 <= score <= 100.0

    def test_register_average_liveness_score_range(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        score = response.json()["average_liveness_score"]
        assert 0.0 <= score <= 1.0

    def test_register_request_id_echoed(self, test_app: TestClient) -> None:
        files = _build_multipart_files(5)
        response = test_app.post(
            "/api/v1/faces/register",
            data={"employee_id": "emp-001"},
            files=files,
            headers={"X-Request-ID": "reg-trace-abc"},
        )
        assert response.headers.get("X-Request-ID") == "reg-trace-abc"

    def test_register_content_type_json(self, test_app: TestClient) -> None:
        response = _post_register(test_app)
        assert "application/json" in response.headers.get("content-type", "")

    def test_register_ten_images_accepted(self, test_app: TestClient) -> None:
        response = _post_register(test_app, image_count=10)
        assert response.status_code == 200


# ------------------------------------------------------------------ #
# Validation / error tests
# ------------------------------------------------------------------ #

class TestRegisterValidation:

    def test_register_too_few_images_rejected(self, test_app: TestClient) -> None:
        """Submitting fewer than 5 images must return 422."""
        files = _build_multipart_files(3)
        response = test_app.post(
            "/api/v1/faces/register",
            data={"employee_id": "emp-001"},
            files=files,
        )
        assert response.status_code == 422
        body = response.json()
        assert "error" in body

    def test_register_too_many_images_rejected(self, test_app: TestClient) -> None:
        """Submitting more than 10 images must return 422."""
        files = _build_multipart_files(11)
        response = test_app.post(
            "/api/v1/faces/register",
            data={"employee_id": "emp-001"},
            files=files,
        )
        assert response.status_code == 422

    def test_register_missing_employee_id_rejected(self, test_app: TestClient) -> None:
        """Missing employee_id form field must return 422."""
        files = _build_multipart_files(5)
        response = test_app.post("/api/v1/faces/register", files=files)
        assert response.status_code == 422

    def test_register_unsupported_image_format_rejected(
        self, test_app: TestClient
    ) -> None:
        """Non-image files must be rejected with 415 or 422."""
        files = [
            ("images", (f"doc_{i}.pdf", io.BytesIO(b"%PDF-fake"), "application/pdf"))
            for i in range(5)
        ]
        response = test_app.post(
            "/api/v1/faces/register",
            data={"employee_id": "emp-001"},
            files=files,
        )
        assert response.status_code in (415, 422, 400)

    def test_register_corrupt_image_rejected(self, test_app: TestClient) -> None:
        """Corrupt/invalid image bytes must return 400."""
        corrupt_bytes = b"\x00\x01\x02NOTANIMAGE"
        files = [
            ("images", (f"bad_{i}.jpg", io.BytesIO(corrupt_bytes), "image/jpeg"))
            for i in range(5)
        ]
        response = test_app.post(
            "/api/v1/faces/register",
            data={"employee_id": "emp-001"},
            files=files,
        )
        # All images fail → no accepted images → 422
        assert response.status_code in (400, 422)

    def test_register_no_images_field_rejected(self, test_app: TestClient) -> None:
        """Missing images field must return 422."""
        response = test_app.post(
            "/api/v1/faces/register",
            data={"employee_id": "emp-001"},
        )
        assert response.status_code == 422

    def test_register_error_response_has_required_fields(
        self, test_app: TestClient
    ) -> None:
        """Error responses must contain error, detail, and status_code."""
        files = _build_multipart_files(2)  # Too few
        response = test_app.post(
            "/api/v1/faces/register",
            data={"employee_id": "emp-001"},
            files=files,
        )
        body = response.json()
        for field in ("error", "detail", "status_code"):
            assert field in body, f"Missing field '{field}' in error response"
