"""
Tests for GET /health endpoint.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


class TestHealthEndpoint:
    """Test suite for the /health endpoint."""

    def test_health_returns_200(self, test_app: TestClient) -> None:
        """Health endpoint must return HTTP 200."""
        response = test_app.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, test_app: TestClient) -> None:
        """Response body must contain all required fields."""
        response = test_app.get("/health")
        body = response.json()

        required_fields = {
            "status",
            "service",
            "version",
            "model",
            "uptime_seconds",
            "model_loaded",
            "environment",
        }
        assert required_fields.issubset(body.keys()), (
            f"Missing fields: {required_fields - body.keys()}"
        )

    def test_health_model_loaded_true(self, test_app: TestClient) -> None:
        """model_loaded must be True because the mock is pre-injected."""
        response = test_app.get("/health")
        assert response.json()["model_loaded"] is True

    def test_health_status_healthy(self, test_app: TestClient) -> None:
        """Status must be 'healthy' when model is loaded."""
        response = test_app.get("/health")
        assert response.json()["status"] == "healthy"

    def test_health_uptime_positive(self, test_app: TestClient) -> None:
        """uptime_seconds must be a non-negative number."""
        response = test_app.get("/health")
        uptime = response.json()["uptime_seconds"]
        assert isinstance(uptime, (int, float))
        assert uptime >= 0

    def test_health_service_name(self, test_app: TestClient) -> None:
        """Service name must match the configured app name."""
        response = test_app.get("/health")
        assert response.json()["service"] == "face-ai-service"

    def test_health_version_present(self, test_app: TestClient) -> None:
        """Version field must be a non-empty string."""
        response = test_app.get("/health")
        version = response.json()["version"]
        assert isinstance(version, str)
        assert len(version) > 0

    def test_health_content_type_json(self, test_app: TestClient) -> None:
        """Response Content-Type must be application/json."""
        response = test_app.get("/health")
        assert "application/json" in response.headers.get("content-type", "")

    def test_health_request_id_header_echoed(self, test_app: TestClient) -> None:
        """X-Request-ID sent in request must be echoed in response."""
        custom_id = "test-health-123"
        response = test_app.get(
            "/health",
            headers={"X-Request-ID": custom_id},
        )
        assert response.headers.get("X-Request-ID") == custom_id

    def test_health_processing_time_header_present(self, test_app: TestClient) -> None:
        """X-Processing-Time-Ms header must be present."""
        response = test_app.get("/health")
        assert "X-Processing-Time-Ms" in response.headers

    def test_health_model_field_is_string(self, test_app: TestClient) -> None:
        """Model field must be a non-empty string."""
        response = test_app.get("/health")
        model = response.json()["model"]
        assert isinstance(model, str)
        assert len(model) > 0
