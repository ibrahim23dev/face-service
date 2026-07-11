"""
Request ID Middleware.

Injects a unique UUID into every request so that all log entries
for a single request share the same correlation ID.

The ID is:
  1. Read from the incoming X-Request-ID header if present (allows the
     NestJS backend to propagate its own trace IDs).
  2. Generated as a new UUID4 if the header is absent.

The ID is:
  - Added to the request state: request.state.request_id
  - Echoed back in the response X-Request-ID header.
"""

from __future__ import annotations

import uuid

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware


class RequestIDMiddleware(BaseHTTPMiddleware):
    """
    Starlette middleware that assigns a request ID to every incoming
    HTTP request and propagates it in the response headers.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        # Prefer caller-supplied ID, fall back to a fresh UUID
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())

        # Make available to all downstream handlers / services
        request.state.request_id = request_id

        response: Response = await call_next(request)

        # Echo the ID back so clients can correlate logs
        response.headers["X-Request-ID"] = request_id
        return response
