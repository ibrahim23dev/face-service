# ============================================================
# Enterprise Face Recognition AI Microservice
# Multi-stage Dockerfile
# ============================================================
# Stage 1: Builder — installs all Python dependencies
# Stage 2: Runtime — copies only the installed packages + app code
#
# Result: lean production image without build tools.
# ============================================================

# ---- Stage 1: Builder ----
FROM python:3.12-slim AS builder

# Prevent Python from writing .pyc files and enable unbuffered stdout
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System dependencies required to build OpenCV, numpy, and InsightFace
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

# Copy requirements first for Docker layer caching
COPY requirements.txt .

# Install into a prefix directory for easy copy to runtime stage
RUN pip install --prefix=/install -r requirements.txt


# ---- Stage 2: Runtime ----
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

# Runtime system libraries only (no build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create a non-root user for security
RUN groupadd --gid 1001 faceservice && \
    useradd --uid 1001 --gid 1001 --no-create-home --shell /bin/bash faceservice

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Create model cache directory and set permissions
RUN mkdir -p /app/models && chown -R faceservice:faceservice /app

WORKDIR /app

# Copy application source
COPY --chown=faceservice:faceservice app/ ./app/

# Pre-download InsightFace Buffalo_L model weights at build time
# so the container is self-contained and doesn't need internet at runtime.
# Comment this out if you prefer to mount models via Docker volume.
RUN python -c "\
import insightface; \
from insightface.app import FaceAnalysis; \
m = FaceAnalysis(name='buffalo_l', root='/app/models', providers=['CPUExecutionProvider']); \
m.prepare(ctx_id=0, det_thresh=0.5, det_size=(640,640)); \
print('Model downloaded successfully')"

# Switch to non-root user
USER faceservice

# Expose the API port
EXPOSE 8000

# Health check for container orchestrators
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Production entrypoint — single worker to share the model singleton
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--log-level", "info", \
     "--access-log"]
