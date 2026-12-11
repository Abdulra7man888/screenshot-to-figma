from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from vision_pipeline.color_sampler import sample_region_colors
from vision_pipeline.detector import OpenCVContourDetector
from vision_pipeline.models import BoundingBox
from vision_pipeline.ocr import (
    NoOpOCR,
    RapidOCREngine,
    create_default_ocr_engine,
)
from vision_pipeline.pipeline import VisionPipeline


def test_detects_subtle_white_card_with_light_gray_border_and_stroke() -> None:
    img = Image.new("RGB", (400, 260), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    # White KPI card with subtle #E2E8F0 2px border on #F8FAFC canvas
    draw.rectangle(
        [40, 40, 360, 220],
        fill="#FFFFFF",
        outline="#E2E8F0",
        width=2,
    )

    buf = BytesIO()
    img.save(buf, format="PNG")

    pipeline = VisionPipeline(
        detector=OpenCVContourDetector(),
        ocr_engine=NoOpOCR(),
    )
    result = pipeline.extract(buf.getvalue())

    containers = [el for el in result.elements if el.kind == "CONTAINER"]
    assert len(containers) >= 1
    card = max(containers, key=lambda c: c.bounds.area)

    assert card.colors is not None
    assert card.colors.background_hex == "#FFFFFF"
    assert card.stroke_hex == "#E2E8F0"


def test_rapidocr_adapter_parses_polygons_and_env_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_output = (
        [
            [
                [[10.0, 20.0], [150.0, 20.0], [150.0, 44.0], [10.0, 44.0]],
                "Total Revenue",
                0.985,
            ],
            [
                [[10.0, 50.0], [90.0, 50.0], [90.0, 74.0], [10.0, 74.0]],
                "   ",
                0.5,
            ],
        ],
        [0.01, 0.01, 0.01],
    )

    engine = RapidOCREngine(client=lambda _arr: fake_output)
    img = Image.new("RGB", (200, 100), "#FFFFFF")
    regions = engine.extract_text(img)

    assert len(regions) == 1
    assert regions[0].text == "Total Revenue"
    assert regions[0].bounds == BoundingBox(x=10.0, y=20.0, width=140.0, height=24.0)
    assert regions[0].confidence == pytest.approx(0.985)

    monkeypatch.setenv("SNAPFIGMA_ENABLE_LOCAL_OCR", "false")
    assert isinstance(create_default_ocr_engine(), NoOpOCR)


def test_high_contrast_text_sampling_on_white_card_and_blue_button() -> None:
    img = Image.new("RGB", (320, 200), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    # White card with dark #0F172A text strokes
    draw.rectangle([20, 20, 300, 90], fill="#FFFFFF", outline="#E2E8F0", width=1)
    draw.rectangle([40, 46, 180, 52], fill="#0F172A")

    # Blue button with white #FFFFFF text strokes
    draw.rectangle([20, 110, 200, 160], fill="#2563EB")
    draw.rectangle([60, 132, 160, 138], fill="#FFFFFF")

    card_colors = sample_region_colors(
        img, BoundingBox(x=20, y=20, width=280, height=70)
    )
    assert card_colors.background_hex == "#FFFFFF"
    assert card_colors.stroke_hex == "#E2E8F0"
    assert card_colors.foreground_hex == "#0F172A"

    btn_colors = sample_region_colors(
        img, BoundingBox(x=20, y=110, width=180, height=50)
    )
    assert btn_colors.background_hex == "#2563EB"
    assert btn_colors.foreground_hex == "#FFFFFF"
