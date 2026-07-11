"""
Global Exception Handlers.

All unhandled exceptions are caught here and converted to a consistent
JSON error envelope:

  {
    "error":      "<short error code>",
    "detail":     "<human-readable message>",
    "request_id": "<UUID from X-Request-ID header>",
    "status_code": <int>
  }

No image data, embeddings, or stack traces are ever exposed in responses.
"""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from loguru import logger

from app.utils.image import (
    ImageDecodeError,
    ImageTooLargeError,
    UnsupportedFormatError,
)


def _request_id(request: Request) -> str | None:
    return request.headers.get("X-Request-ID")


def _error_response(
    request: Request,
    status_code: int,
    error: str,
    detail: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": error,
            "detail": detail,
            "request_id": _request_id(request),
            "status_code": status_code,
        },
    )


def register_exception_handlers(app: FastAPI) -> None:
    """
    Attach all global exception handlers to the FastAPI application.

    Call this in the app factory (main.py) before the app starts serving.
    """

    # ------------------------------------------------------------------ #
    # Pydantic / FastAPI validation errors (422)
    # ------------------------------------------------------------------ #
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        # Collapse all field errors into one human-readable string
        messages = "; ".join(
            f"{' > '.join(str(loc) for loc in e['loc'])}: {e['msg']}"
            for e in errors
        )
        logger.bind(
            request_id=_request_id(request),
            errors=messages
        ).warning("Request validation error")
        return _error_response(
            request,
            status.HTTP_422_UNPROCESSABLE_ENTITY,
            "VALIDATION_ERROR",
            messages,
        )

    # ------------------------------------------------------------------ #
    # Business logic validation errors — ValueError from service layer
    # ------------------------------------------------------------------ #
    @app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request, exc: ValueError
    ) -> JSONResponse:
        message = str(exc)
        logger.bind(
            request_id=_request_id(request),
            detail=message
        ).warning("Business validation error")

        # Map common error keywords to appropriate HTTP codes
        code, http_status = _classify_value_error(message)
        return _error_response(request, http_status, code, message)

    # ------------------------------------------------------------------ #
    # Image decode / format errors (400)
    # ------------------------------------------------------------------ #
    @app.exception_handler(ImageDecodeError)
    async def image_decode_error_handler(
        request: Request, exc: ImageDecodeError
    ) -> JSONResponse:
        logger.bind(
            request_id=_request_id(request),
            detail=str(exc)
        ).warning("Image decode error")
        return _error_response(
            request,
            status.HTTP_400_BAD_REQUEST,
            "INVALID_IMAGE",
            str(exc),
        )

    @app.exception_handler(ImageTooLargeError)
    async def image_too_large_handler(
        request: Request, exc: ImageTooLargeError
    ) -> JSONResponse:
        logger.bind(
            request_id=_request_id(request),
            detail=str(exc)
        ).warning("Image too large")
        return _error_response(
            request,
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            "IMAGE_TOO_LARGE",
            str(exc),
        )

    @app.exception_handler(UnsupportedFormatError)
    async def unsupported_format_handler(
        request: Request, exc: UnsupportedFormatError
    ) -> JSONResponse:
        logger.bind(
            request_id=_request_id(request),
            detail=str(exc)
        ).warning("Unsupported image format")
        return _error_response(
            request,
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            "UNSUPPORTED_FORMAT",
            str(exc),
        )

    # ------------------------------------------------------------------ #
    # Model / runtime errors (503)
    # ------------------------------------------------------------------ #
    @app.exception_handler(RuntimeError)
    async def runtime_error_handler(
        request: Request, exc: RuntimeError
    ) -> JSONResponse:
        logger.bind(
            request_id=_request_id(request),
            error=str(exc)
        ).error("Runtime error")
        return _error_response(
            request,
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "MODEL_ERROR",
            "The AI model encountered an error. Please try again.",
        )

    # ------------------------------------------------------------------ #
    # Catch-all (500)
    # ------------------------------------------------------------------ #
    @app.exception_handler(Exception)
    async def generic_error_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.bind(
            request_id=_request_id(request)
        ).exception("Unhandled exception")
        return _error_response(
            request,
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "INTERNAL_ERROR",
            "An unexpected internal error occurred. Please try again later.",
        )


# ------------------------------------------------------------------ #
# Helper
# ------------------------------------------------------------------ #

def _classify_value_error(message: str) -> tuple[str, int]:
    """Map error message keywords to (error_code, HTTP status)."""
    msg = message.lower()
    if "no face" in msg:
        return "NO_FACE_DETECTED", status.HTTP_422_UNPROCESSABLE_ENTITY
    if "multiple face" in msg:
        return "MULTIPLE_FACES", status.HTTP_422_UNPROCESSABLE_ENTITY
    if "liveness" in msg or "spoof" in msg or "presentation attack" in msg:
        return "SPOOF_DETECTED", status.HTTP_422_UNPROCESSABLE_ENTITY
    if "quality" in msg or "blurry" in msg or "dark" in msg or "overexposed" in msg:
        return "POOR_QUALITY", status.HTTP_422_UNPROCESSABLE_ENTITY
    if "embedding" in msg:
        return "INVALID_EMBEDDING", status.HTTP_400_BAD_REQUEST
    if "resolution" in msg or "too small" in msg:
        return "IMAGE_TOO_SMALL", status.HTTP_400_BAD_REQUEST
    if "image" in msg and ("format" in msg or "decode" in msg):
        return "INVALID_IMAGE", status.HTTP_400_BAD_REQUEST
    return "VALIDATION_ERROR", status.HTTP_422_UNPROCESSABLE_ENTITY
