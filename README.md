# Screenshot-to-Figma Engine

A hybrid **Computer Vision, OCR, Constraint-Solving, and Visual-Verification** system that converts UI screenshots (PNG/JPG/WebP) into clean, editable Figma designs with native **Auto Layout, typography, icons, parametric charts, and closed-loop fidelity repair**.

[![CI](https://github.com/Abdulra7man888/screenshot-to-figma/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Abdulra7man888/screenshot-to-figma/actions/workflows/ci.yml)
![Status](https://img.shields.io/badge/status-Active%20Beta%20(~80%25)-F59E0B)
![Python](https://img.shields.io/badge/Python-3.11%20%2B%20OpenCV%20%2B%20FastAPI-3776AB)
![TypeScript](https://img.shields.io/badge/TypeScript-Figma%20Plugin%20%2B%20IR%20v1-3178C6)
![Redis](https://img.shields.io/badge/queue-Redis%207%20Streams-DC382D)

> **Project Status — Active Beta (~80% Complete, 7/7 CI Jobs Green):** All 7 core services/packages — versioned TS/Python IR schema, FastAPI async job gateway, OpenCV/OCR/icon/chart vision pipeline, deterministic Auto Layout solver, closed-loop visual verifier with residual recovery, Redis Streams worker, and chunked Figma Plugin renderer — are implemented and verified across **23 automated test modules** in GitHub Actions CI. Remaining work focuses on expanding the golden screenshot regression benchmark dataset and production GPU model-serving adapters.

---

## 1. Project Overview & Problem Statement

Turning a static UI screenshot into a genuinely editable Figma file is notoriously difficult: naive image-to-design tools either flatten everything into rasters or produce hundreds of overlapping, absolute-positioned boxes that designers cannot reuse.

**Screenshot-to-Figma Engine** treats screenshot reconstruction as a deterministic, verifiable **3-stage multi-service pipeline** backed by a strict cross-language Intermediate Representation (IR v1):

- **Local Vision & Vectorization:** Combines OpenCV UI primitive detection, OCR with seam stitching, color/gradient/shadow sampling, pixel-gated Lucide SVG icon matching, Bezier SVG vector tracing, and parametric SVG chart reconstruction (donut & candlestick).
- **Deterministic Constraint Layout Solver:** Converts flat bounding boxes into hierarchical Figma **Auto Layout** containers with semantic grouping and an Auto Layout drift guard.
- **Closed-Loop Visual Verification:** Re-renders generated IR via a local compositor / Playwright HTML compiler, computes perceptual diff metrics (SSIM / LPIPS), and runs bounded residual recovery to restore missed visual elements before sending chunked nodes to Figma.

---

## 2. Implementation Status Matrix

| Service / Package | Status | Test Coverage & Highlights |
| --- | --- | --- |
| **IR Schema** (`packages/ir-schema`) | Implemented | Versioned v1 schema shared across TypeScript & Python with automated parity tests |
| **API Gateway** (`apps/api-gateway`) | Implemented | FastAPI async job orchestration, SHA-256 content caching, Redis Streams queue, WebSocket progress (`/v1/jobs/{id}/ws`) |
| **Vision Pipeline** (`services/vision-pipeline`) | Implemented | UI detection, NMS, OCR seam stitching, color/gradient/shadow sampling, pixel-gated Lucide icon matching, Bezier SVG tracing, parametric charts (9 test suites) |
| **Layout Solver** (`services/layout-solver`) | Implemented | Semantic grouping, containment hierarchy, deterministic Auto Layout inference & drift guard (2 test suites) |
| **Visual Verifier** (`services/visual-verifier`) | Implemented | Local compositor, HTML compiler, SSIM/LPIPS metrics, bounded subtree repair & residual recovery (4 test suites) |
| **Pipeline Worker** (`services/pipeline-worker`) | Implemented | End-to-end 3-stage orchestrator & Redis Streams background consumer with E2E integration suite |
| **Figma Desktop Plugin** (`apps/figma-plugin`) | Implemented | Chunked node renderer, font preloader, image cropper, and drag-and-drop PNG/JPG/WebP UI (4 unit test suites) |
| **Golden Benchmark Suite** (`benchmarks/`) | In Progress | Harness structure in place; expanding multi-category screenshot corpus tracking LPIPS, OCR CER, Auto Layout coverage & p95 latency |
| **Cloud GPU Model Serving** | Planned | Optional remote VLM / GPU OCR inference workers behind the existing local/cloud pipeline strategy |

---

## 3. System Architecture

```mermaid
flowchart LR
    Plugin["Figma Desktop Plugin\n(TypeScript · Chunked Renderer)"] -->|Upload PNG/JPG/WebP + WS Progress| GW["API Gateway\n(FastAPI · SHA-256 Cache)"]
    GW -->|Enqueue Job| Redis[("Redis 7 Streams")]
    GW <--> S3[("MinIO / S3 Storage")]
    Redis --> Worker["Pipeline Worker\n(3-Stage Orchestrator)"]
    Worker --> S1["1. Vision Pipeline\nOpenCV · OCR · Icons · Charts"]
    S1 --> S2["2. Layout Solver\nContainment · Auto Layout"]
    S2 --> S3V["3. Visual Verifier\nCompositor · SSIM/LPIPS · Repair"]
    S3V -->|Verified IR v1 JSON| GW
    GW -->|Chunked Nodes| Plugin
```

---

## 4. Tech Stack & Versions

| Layer | Technology | Version | Purpose |
| --- | --- | --- | --- |
| **API & Workers** | Python + FastAPI + Uvicorn + Pydantic | `3.11` / `0.115+` / `2.9+` | Async job gateway, WebSocket streaming, typed IR validation |
| **Computer Vision** | OpenCV (`opencv-python-headless`) + NumPy + Pillow | `4.9+` / `1.26+` / `10.4+` | Primitive detection, Chamfer/IoU icon matching, Bezier tracing, compositor |
| **Queue & Cache** | Redis Streams (`redis:7-alpine`) | `7` | Async job queue, SHA-256 deduplication cache, progress events |
| **Object Storage** | MinIO (`cgr.dev/chainguard/minio`) / S3 | `latest` | Screenshot and rendered artifact storage |
| **Figma Client & Schema** | TypeScript + Node.js | `5.x` / `20` | Shared IR v1 package and Figma Desktop Plugin bundle |
| **CI Pipeline** | GitHub Actions (7 parallel jobs) | — | Automated build, typecheck, unit, and E2E tests on every push/PR |

---

## 5. Prerequisites & Quickstart

- **Docker Desktop** (recommended for full Redis + MinIO + API + Worker stack), **or** **Python 3.11+** for zero-dependency in-memory local mode
- **Node.js 20+** & **npm** (for building the IR schema and Figma Plugin)
- **Figma Desktop** (for running `apps/figma-plugin`)

### Option A — Full Backend via Docker Compose (Redis + MinIO + API + Worker)
```bash
git clone https://github.com/Abdulra7man888/screenshot-to-figma.git
cd screenshot-to-figma
docker compose up
```
API Gateway endpoints on `http://localhost:8000`:
- `GET /health` — Health check
- `POST /v1/jobs` — Submit a screenshot conversion job
- `GET /v1/jobs/{job_id}` — Poll job status & retrieve verified IR JSON
- `WS /v1/jobs/{job_id}/ws` — Real-time stage-by-stage progress stream

### Option B — Local Python (In-Memory, Zero External Services)
```bash
pip install -e ./services/vision-pipeline \
  -e ./services/layout-solver \
  -e ./services/visual-verifier \
  -e ./services/pipeline-worker \
  -e ./apps/api-gateway

SNAPFIGMA_USE_IN_MEMORY_BACKENDS=true PIPELINE_MODE=local \
  uvicorn app.main:app --app-dir apps/api-gateway --reload --port 8000
```

### Load the Figma Desktop Plugin
```bash
cd packages/ir-schema && npm ci && npm run build
cd ../../apps/figma-plugin && npm ci && npm run build
```
In **Figma Desktop**:
1. Go to **Plugins → Development → Import plugin from manifest...**
2. Select `apps/figma-plugin/manifest.json`.
3. Drop any PNG/JPG/WebP screenshot (or click **Load Mock IR**) to synthesize editable Figma Auto Layout layers directly on your canvas.

---

## 6. Repository Structure

```text
├── apps/
│   ├── api-gateway/        # FastAPI REST/WebSocket gateway, SHA-256 cache, Redis Streams producer
│   └── figma-plugin/       # Chunked Figma node renderer, font preloader, crop UI
├── packages/
│   └── ir-schema/          # Versioned Intermediate Representation (v1) TypeScript + JSON contract
├── services/
│   ├── vision-pipeline/    # OpenCV detection, OCR seam stitching, icons, charts, Bezier vectorizer
│   ├── layout-solver/      # Semantic grouping & deterministic Figma Auto Layout constraint solver
│   ├── visual-verifier/    # Local compositor, HTML compiler, SSIM/LPIPS diff & residual recovery
│   └── pipeline-worker/    # 3-stage pipeline orchestrator & Redis Streams worker
├── benchmarks/             # Golden screenshot regression harness (LPIPS, OCR CER, Auto Layout)
├── docker-compose.yml      # Local Redis, MinIO, API Gateway & Pipeline Worker stack
└── .github/workflows/      # 7-job GitHub Actions CI (TS builds/tests + Python service & E2E tests)
```

---

## 7. Running Tests & CI Verification

All **7 CI jobs** run automatically on every push and pull request in [`.github/workflows/ci.yml`](.github/workflows/ci.yml):

```bash
# TypeScript IR Schema & Figma Plugin
(cd packages/ir-schema && npm ci && npm run build && npm test)
(cd apps/figma-plugin && npm ci && npm run typecheck && npm run build && npm test)

# Python Services & End-to-End Pipeline
pytest -v apps/api-gateway/tests
pytest -v services/vision-pipeline/tests
pytest -v services/layout-solver/tests
pytest -v services/visual-verifier/tests
pytest -v services/pipeline-worker/tests
```
