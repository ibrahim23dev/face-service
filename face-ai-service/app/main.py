"""
Enterprise Face Recognition AI Microservice — Application Entry Point.

This module creates and configures the FastAPI application instance.

Startup sequence:
  1. Configure Loguru structured logging
  2. Register global exception handlers
  3. Attach middleware (Request-ID → Logging → CORS)
  4. Include API routers
  5. Load InsightFace model (lifespan context)

The model is loaded exactly ONCE at startup and shared across all
requests — never reloaded per-request.
"""

from __future__ import annotations

import sys
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from loguru import logger

from app.api import health, register, verify
from app.config.settings import get_settings
from app.core.model_loader import load_model
from app.exceptions.handlers import register_exception_handlers
from app.middleware.logging import StructuredLoggingMiddleware
from app.middleware.request_id import RequestIDMiddleware

settings = get_settings()


# ------------------------------------------------------------------ #
# Logging configuration
# ------------------------------------------------------------------ #

def _configure_logging() -> None:
    """
    Set up Loguru to output structured JSON logs in production or
    coloured text logs in development.
    """
    logger.remove()  # Remove the default handler

    if settings.log_format == "json":
        fmt = (
            '{{"time":"{time:YYYY-MM-DDTHH:mm:ss.SSSZ}",'
            '"level":"{level}",'
            '"message":"{message}",'
            '"module":"{module}",'
            '"function":"{function}",'
            '"line":{line}'
            "}}"
        )
    else:
        fmt = (
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "<level>{message}</level>"
        )

    logger.add(
        sys.stdout,
        format=fmt,
        level=settings.log_level,
        colorize=(settings.log_format != "json"),
        serialize=(settings.log_format == "json"),
        backtrace=settings.debug,
        diagnose=settings.debug,
    )


# ------------------------------------------------------------------ #
# Application lifespan (startup / shutdown)
# ------------------------------------------------------------------ #

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.

    Runs setup before the application starts serving requests and
    teardown after it stops.
    """
    # ---- Startup ----
    _configure_logging()

    logger.info(
        "Starting Face Recognition AI Microservice",
        extra={
            "service": settings.app_name,
            "version": settings.app_version,
            "environment": settings.app_env,
        },
    )

    t0 = time.perf_counter()
    load_model()  # Load InsightFace Buffalo_L — blocks until complete
    elapsed = time.perf_counter() - t0

    logger.info(
        "Model ready — service is accepting requests",
        extra={"model_load_seconds": round(elapsed, 3)},
    )

    yield  # Application runs here

    # ---- Shutdown ----
    logger.info("Face Recognition AI Microservice shutting down")


# ------------------------------------------------------------------ #
# Application factory
# ------------------------------------------------------------------ #

def create_application() -> FastAPI:
    """
    Build and return the configured FastAPI application.

    Calling this function is idempotent — it creates a new app
    instance each time.  In production only one instance is created.
    """
    app = FastAPI(
        title="Face Recognition AI Microservice",
        description=(
            "Production-ready enterprise face recognition service powered by "
            "InsightFace ArcFace Buffalo_L. Provides face detection, alignment, "
            "quality validation, passive liveness detection, embedding generation, "
            "and cosine similarity-based verification.\n\n"
            "**This service is stateless.** It never stores images, embeddings, "
            "or any user data."
        ),
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------ #
    # Exception handlers
    # ------------------------------------------------------------------ #
    register_exception_handlers(app)

    # ------------------------------------------------------------------ #
    # Middleware (order matters — outermost added last)
    # ------------------------------------------------------------------ #

    # CORS — must be innermost so headers are set before other middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Processing-Time-Ms"],
    )

    # Structured logging — wraps every request
    app.add_middleware(StructuredLoggingMiddleware)

    # Request ID injection — must be outermost so ID is available to logger
    app.add_middleware(RequestIDMiddleware)

    # ------------------------------------------------------------------ #
    # Routers
    # ------------------------------------------------------------------ #
    app.include_router(health.router)
    app.include_router(register.router)
    app.include_router(verify.router)

    # Redirect root to Swagger UI
    @app.get("/", include_in_schema=False)
    async def root_redirect():
        return RedirectResponse(url="/docs")

    return app


# ------------------------------------------------------------------ #
# Application instance (used by Uvicorn)
# ------------------------------------------------------------------ #

app: FastAPI = create_application()


# ------------------------------------------------------------------ #
# Development entrypoint
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
        workers=1 if settings.debug else settings.workers,
    )
