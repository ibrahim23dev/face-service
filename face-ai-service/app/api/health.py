"""
Health Endpoint.

GET /health

Returns service status, model readiness, and uptime.
Target response time: < 100 ms (no model inference involved).
"""

from __future__ import annotations

import time

from fastapi import APIRouter, status
from loguru import logger

from app.config.settings import get_settings
from app.core.model_loader import get_load_timestamp, is_model_loaded
from app.schemas.response import HealthResponse, HealthStatus

settings = get_settings()

router = APIRouter(tags=["Health"])

# Record the time this module was first imported (process start proxy)
_SERVICE_START_TIME: float = time.time()


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Service health check",
    description=(
        "Returns the current health status of the face recognition service, "
        "including model readiness and service uptime."
    ),
    responses={
        200: {"description": "Service is healthy"},
        503: {"description": "Service is degraded or unhealthy"},
    },
)
async def health_check() -> HealthResponse:
    """
    Lightweight health probe — no model inference, no image processing.

    The NestJS backend and container orchestrators (Kubernetes liveness /
    readiness probes) should poll this endpoint.
    """
    model_loaded = is_model_loaded()
    load_ts = get_load_timestamp()
    uptime = time.time() - _SERVICE_START_TIME

    service_status = HealthStatus.healthy if model_loaded else HealthStatus.degraded

    logger.bind(
        status=service_status,
        model_loaded=model_loaded,
        uptime_seconds=round(uptime, 1),
    ).debug("Health check requested")

    return HealthResponse(
        status=service_status,
        service=settings.app_name,
        version=settings.app_version,
        model=settings.insightface_model_pack,
        uptime_seconds=round(uptime, 2),
        model_loaded=model_loaded,
        environment=settings.app_env,
    )
