from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from vision_pipeline.detector import OmniParserDetector, OpenCVContourDetector
from vision_pipeline.models import BoundingBox, OCRRegion
from vision_pipeline.ocr import MockOCREngine
from vision_pipeline.pipeline import VisionPipeline


def _build_synthetic_ui_png() -> bytes:
    img = Image.new("RGB", (600, 400), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    # Outer card container
    draw.rectangle([40, 40, 560, 360], fill="#FFFFFF", outline="#CBD5E1", width=2)

    # Dark heading bar inside card (simulating text pixels)
    draw.rectangle([72, 76, 310, 96], fill="#0F172A")

    # Small square icon inside card (top-right)
    draw.rectangle([496, 72, 528, 104], fill="#10B981")

    # Primary CTA button inside card
    draw.rectangle([72, 276, 252, 320], fill="#2563EB")
    draw.rectangle([108, 292, 216, 304], fill="#FFFFFF")

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_end_to_end_vision_pipeline_on_synthetic_screenshot() -> None:
    png_bytes = _build_synthetic_ui_png()
    mock_ocr = MockOCREngine(
        regions=[
            OCRRegion(
                text="Welcome Back",
                bounds=BoundingBox(x=72, y=76, width=238, height=20),
                confidence=0.98,
            ),
            OCRRegion(
                text="Get Started",
                bounds=BoundingBox(x=108, y=292, width=108, height=12),
                confidence=0.96,
            ),
        ]
    )

    pipeline = VisionPipeline(
        detector=OpenCVContourDetector(),
        ocr_engine=mock_ocr,
    )
    result = pipeline.extract(png_bytes)

    assert result.image_width == 600
    assert result.image_height == 400
    assert result.canvas_background_hex == "#F8FAFC"
    assert len(result.ocr_regions) == 2

    by_id = {el.id: el for el in result.elements}
    containers = [el for el in result.elements if el.kind == "CONTAINER"]
    buttons = [el for el in result.elements if el.kind == "BUTTON"]
    icons = [el for el in result.elements if el.kind == "ICON"]
    texts = [el for el in result.elements if el.kind == "TEXT"]

    assert len(containers) >= 1
    assert len(buttons) >= 1
    assert len(icons) >= 1
    assert len(texts) == 2

    # Outer card should be a root container with children inside it
    card = max(containers, key=lambda c: c.bounds.area)
    assert card.id in result.root_element_ids
    assert card.colors is not None
    assert card.colors.background_hex in ("#FFFFFF", "#CBD5E1")

    # Button should be nested inside the card and sampled as blue with white text
    primary_btn = buttons[0]
    assert primary_btn.parent_id == card.id
    assert primary_btn.colors is not None
    assert primary_btn.colors.background_hex == "#2563EB"
    assert primary_btn.colors.foreground_hex == "#FFFFFF"

    # Button label OCR text should be nested inside the button
    cta_text = next(t for t in texts if t.text == "Get Started")
    assert cta_text.parent_id == primary_btn.id
    assert by_id[primary_btn.id].children_ids == [cta_text.id]


def test_omniparser_detector_fallback_and_strict_mode() -> None:
    img = Image.new("RGB", (200, 200), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 180, 180], fill="#E2E8F0")

    fallback_detector = OmniParserDetector(
        model_path=None, fallback_to_opencv=True
    )
    assert len(fallback_detector.detect(img)) >= 1

    strict_detector = OmniParserDetector(
        model_path=None, fallback_to_opencv=False
    )
    with pytest.raises(RuntimeError, match="VISION_MODEL_PATH"):
        strict_detector.detect(img)


def test_pipeline_rejects_empty_bytes() -> None:
    pipeline = VisionPipeline()
    with pytest.raises(ValueError, match="must not be empty"):
        pipeline.extract(b"")
