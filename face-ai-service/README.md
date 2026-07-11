# Enterprise Face Recognition AI Microservice

> **Production-ready Python FastAPI service** for computer vision and face recognition.
> Designed to be consumed by a NestJS backend via REST APIs.
> This service is **completely stateless** — it never stores images, embeddings, or any user data.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Endpoints](#endpoints)
4. [Project Structure](#project-structure)
5. [Quick Start](#quick-start)
6. [Docker Deployment](#docker-deployment)
7. [Environment Variables](#environment-variables)
8. [NestJS Integration Guide](#nestjs-integration-guide)
9. [Performance Targets](#performance-targets)
10. [Security](#security)
11. [Testing](#testing)

---

## Overview

### Responsibilities (AI only)

| Capability | Description |
|---|---|
| Face Detection | SCRFD detector from InsightFace Buffalo_L |
| Face Alignment | 5-point landmark affine warp → 112×112 |
| Quality Validation | Blur, brightness, contrast, pose, size, single-face |
| Passive Liveness | Texture, gradient, HF-noise, and reflection analysis |
| Embedding Generation | ArcFace 512-dim L2-normalised vector |
| Face Verification | Cosine similarity with configurable threshold |

### What this service NEVER does

- ❌ Access PostgreSQL / MySQL / any database
- ❌ Save images or embeddings to disk
- ❌ Authenticate users or generate JWT
- ❌ Handle business logic or attendance
- ❌ Know employee information

---

## Architecture

```
NestJS Backend
      │
      │  REST (HTTP)
      ▼
┌─────────────────────────────────────┐
│  FastAPI (Uvicorn)                  │
│  ┌─────────────────────────────┐   │
│  │  Middleware                  │   │
│  │  • RequestID injection       │   │
│  │  • Structured logging        │   │
│  │  • CORS                      │   │
│  └────────────┬────────────────┘   │
│               │                     │
│  ┌────────────▼────────────────┐   │
│  │  API Layer                   │   │
│  │  GET  /health                │   │
│  │  POST /api/v1/faces/register │   │
│  │  POST /api/v1/faces/verify   │   │
│  └────────────┬────────────────┘   │
│               │                     │
│  ┌────────────▼────────────────┐   │
│  │  Service Layer               │   │
│  │  face_detector               │   │
│  │  face_alignment              │   │
│  │  quality                     │   │
│  │  liveness                    │   │
│  │  face_embedding              │   │
│  │  face_verification           │   │
│  └────────────┬────────────────┘   │
│               │                     │
│  ┌────────────▼────────────────┐   │
│  │  InsightFace Buffalo_L       │   │
│  │  (loaded once at startup)    │   │
│  └─────────────────────────────┘   │
└─────────────────────────────────────┘
```

---

## Endpoints

### `GET /health`

Returns service health, model status, and uptime.

```json
{
  "status": "healthy",
  "service": "face-ai-service",
  "version": "1.0.0",
  "model": "buffalo_l",
  "uptime_seconds": 123.45,
  "model_loaded": true,
  "environment": "production"
}
```

---

### `POST /api/v1/faces/register`

**Multipart Form:**

| Field | Type | Description |
|---|---|---|
| `employee_id` | string | Opaque identifier (echoed back) |
| `images` | File[] | 5–10 JPEG/PNG/WebP/BMP images |

**Response:**

```json
{
  "employee_id": "emp-001",
  "embedding": [0.012, -0.045, ...],   // 512 floats — store this!
  "algorithm": "ArcFace-Buffalo_L",
  "embedding_dimension": 512,
  "images_submitted": 5,
  "images_accepted": 5,
  "images_rejected": 0,
  "per_image_results": [...],
  "average_quality_score": 82.4,
  "average_liveness_score": 0.91,
  "processing_time_ms": 1240.5
}
```

> **Important:** Store the `embedding` array in your database. Submit it to `/verify` later.

---

### `POST /api/v1/faces/verify`

**Multipart Form:**

| Field | Type | Description |
|---|---|---|
| `image` | File | Single JPEG/PNG/WebP/BMP image |
| `stored_embedding` | string (JSON) | The 512-dim array from `/register` |

**Response:**

```json
{
  "matched": true,
  "similarity_score": 0.9342,
  "distance": 0.0658,
  "threshold_used": 0.80,
  "quality": { "score": 85.2, "passed": true, ... },
  "liveness": { "score": 0.93, "is_live": true, ... },
  "detected_faces": 1,
  "processing_time_ms": 420.1
}
```

---

## Project Structure

```
face-ai-service/
├── app/
│   ├── api/
│   │   ├── health.py          # GET /health
│   │   ├── register.py        # POST /api/v1/faces/register
│   │   └── verify.py          # POST /api/v1/faces/verify
│   ├── services/
│   │   ├── face_detector.py   # SCRFD face detection
│   │   ├── face_alignment.py  # 5-point landmark alignment
│   │   ├── face_embedding.py  # ArcFace 512-dim embedding
│   │   ├── face_verification.py # Full verify pipeline
│   │   ├── quality.py         # Quality gate service
│   │   └── liveness.py        # Passive anti-spoofing
│   ├── schemas/
│   │   ├── request.py         # Pydantic v2 request models
│   │   └── response.py        # Pydantic v2 response models
│   ├── config/
│   │   └── settings.py        # Pydantic-Settings config
│   ├── core/
│   │   └── model_loader.py    # Singleton InsightFace loader
│   ├── middleware/
│   │   ├── logging.py         # Structured Loguru middleware
│   │   └── request_id.py      # UUID request-ID injection
│   ├── exceptions/
│   │   └── handlers.py        # Global exception handlers
│   ├── utils/
│   │   ├── image.py           # Image decode / validate helpers
│   │   └── similarity.py      # Cosine similarity / L2 normalise
│   └── main.py                # FastAPI app factory + lifespan
├── tests/
│   ├── conftest.py            # Fixtures + mock model
│   ├── test_health.py
│   ├── test_register.py
│   └── test_verify.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.12+
- pip

### Installation

```bash
# Clone / navigate to project
cd face-ai-service

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate     # Windows
# or: source .venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Copy environment template
copy .env.example .env     # Windows
# or: cp .env.example .env  # Linux/macOS

# Start the service
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open Swagger UI: **http://localhost:8000/docs**

---

## Docker Deployment

### CPU (recommended for most servers)

```bash
# Build and start
docker compose up --build -d

# View logs
docker compose logs -f face-ai-service

# Stop
docker compose down
```

### GPU (NVIDIA)

```bash
# Requires nvidia-container-toolkit on the host
docker compose --profile gpu up --build -d
```

### Health check

```bash
curl http://localhost:8000/health
```

---

## Environment Variables

Copy `.env.example` to `.env` and adjust:

| Variable | Default | Description |
|---|---|---|
| `INSIGHTFACE_MODEL_PACK` | `buffalo_l` | Model pack name |
| `INSIGHTFACE_MODEL_DIR` | `/app/models` | Model cache directory |
| `INSIGHTFACE_CTX_ID` | `0` | 0=CPU, GPU device id for CUDA |
| `FACE_MATCH_THRESHOLD` | `0.80` | Cosine similarity match threshold |
| `LIVENESS_THRESHOLD` | `0.70` | Liveness score threshold |
| `MIN_QUALITY_SCORE` | `60.0` | Minimum composite quality score |
| `MIN_REGISTER_IMAGES` | `5` | Minimum images for registration |
| `MAX_REGISTER_IMAGES` | `10` | Maximum images for registration |
| `BLUR_THRESHOLD` | `100.0` | Laplacian variance (below = blurry) |
| `MIN_BRIGHTNESS` | `40` | Minimum pixel brightness |
| `MAX_BRIGHTNESS` | `220` | Maximum pixel brightness |
| `LOG_LEVEL` | `INFO` | Loguru log level |
| `LOG_FORMAT` | `json` | `json` or `text` |

---

## NestJS Integration Guide

### Register Face

```typescript
// NestJS service method
async registerFace(employeeId: string, imageBuffers: Buffer[]): Promise<FaceEmbedding> {
  const form = new FormData();
  form.append('employee_id', employeeId);
  for (let i = 0; i < imageBuffers.length; i++) {
    form.append('images', new Blob([imageBuffers[i]], { type: 'image/jpeg' }), `face_${i}.jpg`);
  }

  const response = await fetch('http://face-ai-service:8000/api/v1/faces/register', {
    method: 'POST',
    body: form,
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail);
  }

  const result = await response.json();
  // Store result.embedding (512-dim array) in your database
  return result;
}
```

### Verify Face

```typescript
async verifyFace(imageBuffer: Buffer, storedEmbedding: number[]): Promise<VerifyResult> {
  const form = new FormData();
  form.append('image', new Blob([imageBuffer], { type: 'image/jpeg' }), 'probe.jpg');
  form.append('stored_embedding', JSON.stringify(storedEmbedding));

  const response = await fetch('http://face-ai-service:8000/api/v1/faces/verify', {
    method: 'POST',
    body: form,
  });

  const result = await response.json();
  return result; // result.matched tells you if it's the same person
}
```

---

## Performance Targets

| Endpoint | Target | Notes |
|---|---|---|
| `GET /health` | < 100 ms | No inference |
| `POST /register` (5 images) | < 2 s | CPU; <800ms on GPU |
| `POST /verify` | < 800 ms | CPU; <300ms on GPU |

---

## Security

- ✅ Images processed **entirely in memory** — never written to disk
- ✅ Embeddings **never logged** — only scores are logged
- ✅ Uploaded files **closed and garbage-collected** after each request
- ✅ Non-root Docker user (`faceservice:faceservice`)
- ✅ No database access of any kind
- ✅ Consistent error responses — no stack traces or model internals exposed
- ✅ `X-Request-ID` header for distributed tracing

---

## Testing

```bash
# Install test dependencies (included in requirements.txt)
pip install pytest pytest-asyncio

# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --tb=short
```

> Tests use a mocked InsightFace model — no GPU or model weights required to run the test suite.

---

## Swagger Documentation

Available at runtime:

| URL | Description |
|---|---|
| `http://localhost:8000/docs` | Interactive Swagger UI |
| `http://localhost:8000/redoc` | ReDoc documentation |
| `http://localhost:8000/openapi.json` | Raw OpenAPI 3.x schema |
