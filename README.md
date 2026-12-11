# Screenshot-to-Figma Engine

Production-grade system that converts any UI screenshot into a clean, editable Figma design with native Auto Layout, accurate typography, and verified visual fidelity.

## Architecture

1. **Figma Plugin (`apps/figma-plugin`)**: Chunked node renderer, font preloader, and UI iframe image cropper.
2. **IR Schema (`packages/ir-schema`)**: Versioned Intermediate Representation (v1) shared across TypeScript and Python.
3. **API Gateway (`apps/api-gateway`)**: Async job orchestration, presigned uploads, perceptual hash caching, and WebSocket progress.
4. **Vision Pipeline (`services/vision-pipeline`)**: UI object detection, OCR, color sampling, and VLM semantic grouping.
5. **Layout Solver (`services/layout-solver`)**: Deterministic constraint solver converting bounding boxes into Figma Auto Layout.
6. **Visual Verifier (`services/visual-verifier`)**: Headless Playwright rendering + LPIPS/SSIM perceptual diffing and targeted repair.

## Development Workflow

See `docs/ANTIGRAVITY_WORKFLOW.md` for the phased implementation roadmap, branching strategy, and PR review gates.
