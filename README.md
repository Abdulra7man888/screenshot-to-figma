# Screenshot-to-Figma Engine

Production-grade system that converts any UI screenshot into a clean, editable Figma design with native Auto Layout, accurate typography, and verified visual fidelity.

## Architecture

1. **Figma Plugin (`apps/figma-plugin`)**: Chunked node renderer, font preloader, and UI iframe image cropper.
2. **IR Schema (`packages/ir-schema`)**: Versioned Intermediate Representation (v1) shared across TypeScript and Python.
3. **API Gateway (`apps/api-gateway`)**: Async job orchestration, SHA-256 caching, Redis Streams queue, and WebSocket progress.
4. **Vision Pipeline (`services/vision-pipeline`)**: UI object detection, OCR, color sampling, and containment hierarchy.
5. **Layout Solver (`services/layout-solver`)**: Semantic grouping + deterministic constraint solver converting bounding boxes into Figma Auto Layout.
6. **Visual Verifier (`services/visual-verifier`)**: HTML/Playwright/Pillow preview rendering + SSIM/LPIPS perceptual diffing and bounded subtree repair.
7. **Pipeline Worker (`services/pipeline-worker`)**: End-to-end 3-stage orchestrator and background Redis Streams worker.

## Quickstart

### 1. Run the Backend Stack

**Option A — Docker Compose (Redis + MinIO + API Gateway + Worker):**
```bash
docker compose up
```
The API Gateway will be available at `http://localhost:8000` (`GET /health`, `POST /v1/jobs`, `GET /v1/jobs/{job_id}`, `WS /v1/jobs/{job_id}/ws`).

**Option B — Local Python (in-memory, zero external services):**
```bash
pip install -e ./services/vision-pipeline -e ./services/layout-solver -e ./services/visual-verifier -e ./services/pipeline-worker -e ./apps/api-gateway
SNAPFIGMA_USE_IN_MEMORY_BACKENDS=true PIPELINE_MODE=local uvicorn app.main:app --app-dir apps/api-gateway --reload --port 8000
```

### 2. Build & Load the Figma Plugin

```bash
cd packages/ir-schema && npm ci && npm run build
cd ../../apps/figma-plugin && npm ci && npm run build
```

Then in **Figma Desktop**:
1. Go to **Plugins → Development → Import plugin from manifest...**
2. Select `apps/figma-plugin/manifest.json`.
3. Launch the plugin, drop a PNG/JPG/WebP screenshot (or click **Load Mock IR**) to render directly onto your canvas.

## Development Workflow

See `docs/ANTIGRAVITY_WORKFLOW.md` for the phased implementation roadmap, branching strategy, and PR review gates.
