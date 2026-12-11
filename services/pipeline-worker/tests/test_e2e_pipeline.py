from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw
from starlette.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.models.ir import DesignDocument
from app.services.cache import InMemoryIRCache
from app.services.queue import InMemoryJobQueue
from layout_solver.compiler import compute_auto_layout_coverage
from pipeline_worker.orchestrator import ScreenshotToIRPipeline
from vision_pipeline.detector import OpenCVContourDetector
from vision_pipeline.models import BoundingBox, OCRRegion
from vision_pipeline.ocr import MockOCREngine
from vision_pipeline.pipeline import VisionPipeline


def _build_synthetic_ui_screenshot() -> bytes:
    """
    Generate a clean 800x520 synthetic UI screenshot with:
      - Top navbar (#FFFFFF)
      - Two vertically stacked cards (#FFFFFF) with subtle borders
      - A primary blue CTA button (#2563EB) inside the second card
    """
    img = Image.new("RGB", (800, 520), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    # Top navbar
    draw.rectangle([20, 16, 780, 72], fill="#FFFFFF", outline="#CBD5E1", width=2)

    # Card 1
    draw.rectangle([40, 100, 760, 260], fill="#FFFFFF", outline="#CBD5E1", width=2)

    # Card 2 with primary CTA button inside
    draw.rectangle([40, 290, 760, 480], fill="#FFFFFF", outline="#CBD5E1", width=2)
    draw.rectangle([72, 404, 252, 448], fill="#2563EB")

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_deterministic_pipeline() -> ScreenshotToIRPipeline:
    ocr = MockOCREngine(
        regions=[
            OCRRegion(
                text="SnapFigma",
                bounds=BoundingBox(x=44, y=32, width=140, height=24),
                confidence=0.98,
            ),
            OCRRegion(
                text="Overview",
                bounds=BoundingBox(x=72, y=124, width=160, height=28),
                confidence=0.97,
            ),
            OCRRegion(
                text="Get Started",
                bounds=BoundingBox(x=104, y=418, width=116, height=16),
                confidence=0.96,
            ),
        ]
    )
    return ScreenshotToIRPipeline(
        vision_pipeline=VisionPipeline(
            detector=OpenCVContourDetector(),
            ocr_engine=ocr,
        ),
        max_repair_passes=1,
    )


def test_orchestrator_runs_all_three_stages_and_reports_ordered_progress() -> None:
    png_bytes = _build_synthetic_ui_screenshot()
    pipeline = _build_deterministic_pipeline()

    events: list[tuple[str, int, str]] = []
    result = pipeline.run(
        png_bytes,
        on_progress=lambda stage, pct, msg: events.append((stage, pct, msg)),
    )

    assert [(stage, pct) for stage, pct, _ in events] == [
        ("PROCESSING", 20),
        ("PROCESSING", 60),
        ("VERIFYING", 90),
        ("COMPLETED", 100),
    ]

    validated = DesignDocument.model_validate(result.ir_doc)
    assert validated.version == "1.0"
    assert validated.root.type == "FRAME"
    assert result.auto_layout_coverage >= 80.0
    assert result.final_ssim > 0.0
    assert result.passes_executed <= 1


def test_full_stack_api_gateway_local_mode_end_to_end() -> None:
    png_bytes = _build_synthetic_ui_screenshot()
    cache = InMemoryIRCache()
    queue = InMemoryJobQueue()
    settings = Settings(
        use_in_memory_backends=True,
        pipeline_mode="local",
    )
    app = create_app(
        settings=settings,
        cache=cache,
        queue=queue,
        pipeline=_build_deterministic_pipeline(),
    )

    with TestClient(app) as client:
        # 1. Submit screenshot via POST /v1/jobs (runs local pipeline in background)
        create_resp = client.post(
            "/v1/jobs",
            files={"file": ("ui.png", png_bytes, "image/png")},
        )
        assert create_resp.status_code == 202
        created = create_resp.json()
        assert created["cached"] is False
        job_id = created["job_id"]

        # 2. Poll GET /v1/jobs/{job_id} — background task completes before response finishes in TestClient
        status_resp = client.get(f"/v1/jobs/{job_id}")
        assert status_resp.status_code == 200
        job_data = status_resp.json()
        assert job_data["status"] == "COMPLETED"
        assert job_data["progress"] == 100
        assert job_data["result"] is not None

        validated = DesignDocument.model_validate(job_data["result"])
        coverage, _, _ = compute_auto_layout_coverage(job_data["result"])
        assert validated.version == "1.0"
        assert coverage >= 80.0

        # 3. Verify WebSocket replays ordered progress events through COMPLETED
        ws_events: list[dict] = []
        with client.websocket_connect(f"/v1/jobs/{job_id}/ws") as ws:
            while True:
                ev = ws.receive_json()
                ws_events.append(ev)
                if ev["status"] in ("COMPLETED", "FAILED"):
                    break

        assert [e["status"] for e in ws_events] == [
            "QUEUED",
            "PROCESSING",
            "PROCESSING",
            "VERIFYING",
            "COMPLETED",
        ]
        assert [e["percent"] for e in ws_events] == [0, 20, 60, 90, 100]

        # 4. Resubmitting the identical PNG hits the SHA-256 cache immediately
        cached_resp = client.post(
            "/v1/jobs",
            files={"file": ("ui-duplicate.png", png_bytes, "image/png")},
        )
        assert cached_resp.status_code == 200
        cached_data = cached_resp.json()
        assert cached_data["cached"] is True
        assert cached_data["status"] == "COMPLETED"
        assert DesignDocument.model_validate(cached_data["result"]).version == "1.0"
