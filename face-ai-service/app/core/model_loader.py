"""
InsightFace Model Loader — Singleton Pattern.

The heavyweight Buffalo_L model pack (SCRFD detector + ArcFace recogniser)
is loaded exactly ONCE during application startup and shared across all
requests via FastAPI dependency injection.

Design principles:
  - Thread-safe lazy initialisation guarded by a threading.Lock.
  - The FaceAnalysis object is never re-created per-request.
  - Model artefacts are stored at INSIGHTFACE_MODEL_DIR so Docker
    volume mounts can be used to skip download on every container start.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

import insightface
from insightface.app import FaceAnalysis
from loguru import logger

from app.config.settings import get_settings

settings = get_settings()

# --------------------------------------------------------------------------- #
# Internal singleton state — never access these directly from outside.
# --------------------------------------------------------------------------- #
_model_instance: Optional[FaceAnalysis] = None
_model_lock: threading.Lock = threading.Lock()
_load_time: Optional[float] = None


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def load_model() -> FaceAnalysis:
    """
    Initialise and return the InsightFace FaceAnalysis singleton.

    Safe to call multiple times — only the first call performs the
    actual model load.  Subsequent calls return the cached instance.

    Raises:
        RuntimeError: If the model fails to load (e.g. missing weights).
    """
    global _model_instance, _load_time

    if _model_instance is not None:
        return _model_instance

    with _model_lock:
        # Double-checked locking — another thread may have loaded while we waited.
        if _model_instance is not None:
            return _model_instance

        model_dir = Path(settings.insightface_model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        logger.bind(
            model_pack=settings.insightface_model_pack,
            model_dir=str(model_dir),
            ctx_id=settings.insightface_ctx_id,
        ).info("Loading InsightFace model pack")

        t0 = time.perf_counter()

        try:
            app = FaceAnalysis(
                name=settings.insightface_model_pack,
                root=str(model_dir),
                providers=_get_providers(),
            )
            # det_size controls SCRFD input resolution — larger = more accurate but slower.
            app.prepare(
                ctx_id=settings.insightface_ctx_id,
                det_thresh=settings.face_detection_threshold,
                det_size=(
                    settings.face_detection_size,
                    settings.face_detection_size,
                ),
            )
        except Exception as exc:
            logger.bind(error=str(exc)).error("Failed to load InsightFace model")
            raise RuntimeError(
                f"InsightFace model load failed: {exc}"
            ) from exc

        elapsed = time.perf_counter() - t0
        _load_time = time.time()
        _model_instance = app

        logger.bind(
            model_pack=settings.insightface_model_pack,
            load_seconds=round(elapsed, 3),
        ).info("InsightFace model loaded successfully")

        return _model_instance


def get_model() -> FaceAnalysis:
    """
    FastAPI dependency — returns the already-loaded model singleton.

    Usage::

        @router.post("/endpoint")
        async def endpoint(model: FaceAnalysis = Depends(get_model)):
            ...

    Raises:
        RuntimeError: If the model has not been loaded yet (i.e. startup
                      lifespan event failed).
    """
    if _model_instance is None:
        raise RuntimeError(
            "InsightFace model is not loaded. "
            "Ensure load_model() is called in the application lifespan."
        )
    return _model_instance


def is_model_loaded() -> bool:
    """Return True if the model singleton has been successfully initialised."""
    return _model_instance is not None


def get_load_timestamp() -> Optional[float]:
    """Return the Unix timestamp when the model was loaded, or None."""
    return _load_time


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #


def _get_providers() -> list[str]:
    """
    Return the ONNX execution providers in priority order.

    - If ctx_id == 0 (CPU-only), use CPUExecutionProvider.
    - Otherwise attempt CUDAExecutionProvider first, fall back to CPU.
    """
    if settings.insightface_ctx_id == 0:
        return ["CPUExecutionProvider"]
    return ["CUDAExecutionProvider", "CPUExecutionProvider"]
