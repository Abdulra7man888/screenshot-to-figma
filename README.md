# Screenshot-to-Figma Engine (Beta)

> **Status: Beta.** This project is under active development. Results are best-effort and are **not guaranteed to be 100% pixel-accurate** on every screenshot — complex gradients, dense overlapping charts, custom icon sets, or non-standard fonts may need manual tweaks in Figma.

Convert UI screenshots into editable Figma designs with native Auto Layout, reconstructed typography, SVG charts/icons, and an iterative visual-verification loop.

---

## Conversion Modes

Choose a mode in the **Figma Plugin**, via `mode` on `POST /v1/jobs`, or via `--mode` in `scripts/batch_convert.py`:

| Mode | API Value | Description |
| :--- | :--- | :--- |
| **Pure Precision (No AI)** | `deterministic` | Offline deterministic sub-pixel geometry, PSF typography estimation, 4-corner radii, 2D Auto Layout, and local CPU OCR (`RapidOCR`). No VLM or cloud API required. |
| **Hybrid (Math + AI, Beta)** | `hybrid` | Runs the same deterministic precision core plus optional AI modules (local or cloud VLM semantic layout planning, residual patch repair, semantic layer naming, and optional SAM2 / SigLIP ONNX enhancers). Falls back gracefully to deterministic logic if optional AI backends are unavailable. |

---

## AI Models & What We Tested

### What Is Installed & Tested in Our Default Local Setup
In our local CPU-oriented development environment (`.venv312`), the following core packages are installed and actively tested:

- **OCR:** `rapidocr-onnxruntime` (default lightweight CPU ONNX OCR)
- **Vision & Geometry:** `opencv-python-headless` + `numpy` + `Pillow`
- **Runtime & HTTP:** `onnxruntime` (CPU provider) + `httpx` (for calling local OpenAI-compatible VLM servers like Ollama / `llama.cpp`)

The **default VLM configured in code** for Hybrid mode is **`qwen2.5vl:7b`** served locally via Ollama at `http://127.0.0.1:11434/v1` (with `gpt-4o-mini` supported as an optional cloud fallback if `OPENAI_API_KEY` is set).

### Optional Modules (Not Installed by Default)
The codebase includes hooks for heavier optional models and verifiers. These are **not installed** in the base local CPU venv and require extra packages/weights:

- **`surya`** (alternative OCR engine, better multilingual/Arabic support in some cases)
- **`ultralytics` (YOLO / OmniParser)** UI element detector via `VISION_MODEL_PATH`
- **SAM2 ONNX** box refiner via `SNAPFIGMA_SAM2_ONNX_PATH`
- **SigLIP-Base ONNX** semantic icon matcher via `SNAPFIGMA_SIGLIP_ONNX_PATH` and `SNAPFIGMA_ICON_INDEX_PATH`
- **`openai`** SDK for optional cloud VLM semantic grouping (`gpt-4o-mini`)
- **`playwright`**, **`torch`**, **`lpips`** for browser rendering and learned perceptual diffing

> **Note on testing:** Our automated unit tests and default local runs use **Pure Precision (`deterministic`)** with `RapidOCR` + OpenCV on CPU (and mocked clients for VLM/SAM2/SigLIP tests). Live GPU/VLM quality will vary by the model and quantization you run.

---

## Model Alternatives by Hardware

Because Hybrid mode talks to any **OpenAI-compatible vision endpoint** (`SNAPFIGMA_VLM_URL` + `SNAPFIGMA_VLM_MODEL`), you can swap models based on your hardware:

| Hardware Tier | Recommended Mode | Local / Cloud VLM Option | Notes |
| :--- | :--- | :--- | :--- |
| **CPU only / Laptop** | `deterministic` (Pure Precision) | None required (default: `RapidOCR` + OpenCV) | Fastest and most predictable. Set `SNAPFIGMA_ENABLE_VLM=false` if you want to ensure zero VLM calls. |
| **8–12 GB VRAM GPU** | `hybrid` (Beta) | `qwen2.5vl:7b` (default, quantized Q4 via Ollama) or smaller VLMs such as `qwen2.5vl:3b` / `llama3.2-vision` | Good balance for semantic layout planning, layer naming, and residual repair. |
| **16–24+ GB VRAM GPU** | `hybrid` (Beta) | Larger quantized VLMs (e.g. `qwen2.5vl:7b` FP16/Q8, `qwen2.5vl:32b` Q4, or newer Qwen-VL / Llama-Vision models served via Ollama / vLLM / `llama.cpp`) | Higher semantic accuracy and better handling of complex UIs; adjust `SNAPFIGMA_VLM_TIMEOUT` if needed. |
| **No local GPU (Cloud API)** | `hybrid` (Beta) | `gpt-4o-mini` (via `OPENAI_API_KEY`) or any OpenAI-compatible vision API endpoint | Requires sending screenshot crops to a third-party provider; keep API keys strictly in local env vars. |

### Using Hybrid Mode with Ollama (Local Example)

1. Install [Ollama](https://ollama.com) and pull the default model (or another vision model):
   ```bash
   ollama pull qwen2.5vl:7b
   ```
2. Start the backend with Hybrid/VLM settings enabled:
   ```bash
   SNAPFIGMA_DEVICE=auto \
   SNAPFIGMA_VLM_URL=http://127.0.0.1:11434/v1 \
   SNAPFIGMA_VLM_MODEL=qwen2.5vl:7b \
   SNAPFIGMA_ENABLE_VLM=true \
   SNAPFIGMA_ENABLE_SEMANTIC_PLANNER=true \
   SNAPFIGMA_USE_IN_MEMORY_BACKENDS=true \
   PIPELINE_MODE=local \
   uvicorn app.main:app --app-dir apps/api-gateway --port 8000
   ```
   *(On Windows PowerShell, set each env var with `$env:NAME='value'` before running `uvicorn`.)*
3. In the Figma Plugin, select **Hybrid (Math + AI)** and click **Convert**.

---

## Environment Variables Reference

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `SNAPFIGMA_DEVICE` | `auto` | Execution device: `auto`, `cpu`, `cuda`, or `mps`. |
| `SNAPFIGMA_VLM_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible local/remote VLM base URL (e.g. Ollama, vLLM, `llama.cpp`). |
| `SNAPFIGMA_VLM_MODEL` | `qwen2.5vl:7b` | Model name sent to the VLM endpoint. |
| `SNAPFIGMA_VLM_TIMEOUT` | `120` | Request timeout in seconds for VLM calls. |
| `SNAPFIGMA_ENABLE_VLM` | `true` | Enable/disable VLM calls during Hybrid semantic grouping and residual recovery. |
| `SNAPFIGMA_ENABLE_SEMANTIC_PLANNER` | `false` | Enable VLM semantic layout planning pass in `vision-pipeline`. |
| `SNAPFIGMA_ENABLE_LOCAL_OCR` | `true` | Enable/disable local OCR extraction. |
| `SNAPFIGMA_OCR_ENGINE` | `auto` | OCR engine preference: `auto`, `surya`, or `rapidocr`. |
| `SNAPFIGMA_OCR_LANG` | `auto` | OCR language hint (e.g. `auto`, `en`, `ar`). |
| `SNAPFIGMA_SAM2_ONNX_PATH` | *(unset)* | Optional path to a local SAM2 ONNX model for box refinement. |
| `SNAPFIGMA_SIGLIP_ONNX_PATH` | *(unset)* | Optional path to a local SigLIP-Base ONNX model for icon matching. |
| `SNAPFIGMA_ICON_INDEX_PATH` | *(unset)* | Optional path to precomputed Lucide/Tabler icon embeddings index. |
| `VISION_MODEL_PATH` | *(unset)* | Optional path to a YOLO/OmniParser `.onnx` or `.pt` UI detector model. |
| `OPENAI_API_KEY` | *(unset)* | Optional key for `gpt-4o-mini` fallback in `layout-solver` (`vlm_grouper.py`). |
| `SNAPFIGMA_USE_IN_MEMORY_BACKENDS` | `false` | Set `true` to run API Gateway with in-memory cache/queue (no Redis/MinIO needed). |
| `PIPELINE_MODE` | `local` | `local` (runs in-process in API Gateway) or `distributed` (Redis Streams worker). |

---

## Architecture

1. **Figma Plugin (`apps/figma-plugin`)**: Chunked node renderer, font preloader, mode selector (`Pure Precision` / `Hybrid`), batch `.ir.json` importer, and UI iframe image cropper.
2. **IR Schema (`packages/ir-schema`)**: Versioned Intermediate Representation (v1) shared across TypeScript and Python.
3. **API Gateway (`apps/api-gateway`)**: Async job orchestration, mode-scoped SHA-256 caching, Redis Streams queue, and WebSocket progress.
4. **Vision Pipeline (`services/vision-pipeline`)**: UI object detection, OCR (`RapidOCR` / optional `Surya`), color sampling, icon matching, SVG vectorization, and optional semantic planning / SAM2 refinement.
5. **Layout Solver (`services/layout-solver`)**: Semantic grouping + deterministic XY-cut / constraint solver converting bounding boxes into Figma Auto Layout.
6. **Visual Verifier (`services/visual-verifier`)**: Preview rendering, SSIM/LPIPS diffing, and bounded deterministic/hybrid residual repair.
7. **Pipeline Worker (`services/pipeline-worker`)**: End-to-end 3-stage orchestrator and background Redis Streams worker.
8. **Batch CLI (`scripts/batch_convert.py`)**: Convert folders of screenshots offline into `.ir.json` + manifest files for bulk import in the plugin.

---

## Quickstart

### 1. Run the Backend Stack

**Option A — Docker Compose (Redis + MinIO + API Gateway + Worker):**
```bash
docker compose up
```
The API Gateway will be available at `http://localhost:8000` (`GET /health`, `GET /docs`, `POST /v1/jobs`, `GET /v1/jobs/{job_id}`, `WS /v1/jobs/{job_id}/ws`).

> **Security note:** The default MinIO credentials (`admin` / `password123`) in `docker-compose.yml` and `apps/api-gateway/app/config.py` are **strictly for local development**. Change them before deploying anywhere beyond localhost, and never commit `.env`, `.env.local`, or API keys to Git.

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
3. Launch the plugin, pick **Pure Precision (No AI)** or **Hybrid (Math + AI)**, and drop a PNG/JPG/WebP screenshot (or click **Load Mock IR**).

### 3. Batch Convert Screenshots (Optional CLI)

```bash
python scripts/batch_convert.py --input-dir ./screenshots --output-dir ./out --mode deterministic
```
Then use **Batch Import (.ir.json / Manifest)** inside the Figma plugin.

---

## Development Workflow

See `docs/ANTIGRAVITY_WORKFLOW.md` for the phased implementation roadmap, branching strategy, and PR review gates.
