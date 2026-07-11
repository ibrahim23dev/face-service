"""
Structured Logging Middleware.

Logs every request and response using Loguru in a structured format.

What IS logged:
  - Method, path, status code
  - Processing time
  - Request ID
  - Client IP (if available)
  - Quality score / liveness score (added by endpoint handlers via request.state)

What is NEVER logged:
  - Image binary data
  - Face embeddings
  - Uploaded file contents
  - Query parameters that may contain sensitive data
"""

from __future__ import annotations

import time

from fastapi import Request, Response
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware


class StructuredLoggingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that emits a structured log entry for every HTTP request.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        t_start = time.perf_counter()

        # Gather safe request metadata
        request_id = getattr(request.state, "request_id", None)
        client_ip = self._get_client_ip(request)

        logger.bind(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            client_ip=client_ip,
        ).info("Request started")

        response: Response = await call_next(request)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        logger.bind(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            processing_time_ms=round(elapsed_ms, 2),
            client_ip=client_ip,
        ).info("Request completed")

        # Attach processing time header for observability
        response.headers["X-Processing-Time-Ms"] = str(round(elapsed_ms, 2))
        return response

    @staticmethod
    def _get_client_ip(request: Request) -> str:
        """Extract client IP, respecting X-Forwarded-For from reverse proxies."""
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            # Take the first (client) address from the chain
            return forwarded_for.split(",")[0].strip()
        if request.client:
            return request.client.host
        return "unknown"
