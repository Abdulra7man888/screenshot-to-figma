# Antigravity Engineering Workflow

## Rules for Every Task
1. Never push directly to `main`. Create a feature branch: `feat/phase-<N>-<short-name>`.
2. Implement only the scoped module for the current phase.
3. Include unit tests and type checks for all new code.
4. Open a Pull Request against `main` with a clear summary and test results.
5. Wait for code review and address all inline comments before merging.

## Implementation Phases
- **Phase 0**: Shared IR v1 schema (`packages/ir-schema`) + CI setup.
- **Phase 1**: Production Figma Plugin (`apps/figma-plugin`) with chunked rendering & font preloading.
- **Phase 2**: FastAPI Gateway (`apps/api-gateway`), Redis queue, pHash cache, WebSocket progress.
- **Phase 3**: Vision & OCR pipeline (`services/vision-pipeline`).
- **Phase 4**: VLM semantic grouping + deterministic Auto Layout solver (`services/layout-solver`).
- **Phase 5**: Playwright visual verifier + LPIPS/SSIM repair loop (`services/visual-verifier`).
- **Phase 6**: Production hardening, icon library matching, RTL support, golden benchmarks.
