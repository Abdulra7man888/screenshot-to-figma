from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image, ImageDraw

from vision_pipeline.color_sampler import sample_region_colors
from vision_pipeline.detector import (
    OpenCVContourDetector,
    _classify_box,
    _is_chart_region,
    _mark_grid_cells,
)
from vision_pipeline.models import BoundingBox, OCRRegion
from vision_pipeline.ocr import (
    MockOCREngine,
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


def _make_line_chart_patch(
    bg_hex: str,
    line_hex: str,
    fill_hex: str,
    border_hex: str,
    width: int = 320,
    height: int = 160,
) -> np.ndarray:
    img = Image.new("RGB", (width, height), bg_hex)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width - 1, height - 1], outline=border_hex, width=2)

    xs = np.linspace(16, width - 16, 40)
    ys = height * 0.55 - np.sin(np.linspace(0, 2.5 * np.pi, 40)) * (height * 0.25)
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)]

    area_poly = [(pts[0][0], float(height - 14)), *pts, (pts[-1][0], float(height - 14))]
    draw.polygon(area_poly, fill=fill_hex)
    draw.line(pts, fill=line_hex, width=3)
    return np.asarray(img, dtype=np.uint8)


def test_chart_region_classifies_dark_and_light_charts_as_chart_and_solid_cards_as_container() -> None:
    canvas_area = 1280.0 * 720.0

    # Dark-mode finance area chart
    dark_chart = _make_line_chart_patch(
        bg_hex="#0F172A",
        line_hex="#10B981",
        fill_hex="#103A35",
        border_hex="#1E293B",
    )
    assert _is_chart_region(dark_chart) is True
    assert _classify_box(320.0, 160.0, canvas_area, dark_chart) == "CHART"

    # Light-mode SaaS line/area chart
    light_chart = _make_line_chart_patch(
        bg_hex="#FFFFFF",
        line_hex="#4F46E5",
        fill_hex="#E0E7FF",
        border_hex="#E2E8F0",
    )
    assert _is_chart_region(light_chart) is True
    assert _classify_box(320.0, 160.0, canvas_area, light_chart) == "CHART"

    # Plain solid dark card with subtle border must remain CONTAINER
    dark_card = Image.new("RGB", (320, 160), "#0F172A")
    ImageDraw.Draw(dark_card).rectangle([0, 0, 319, 159], outline="#1E293B", width=2)
    dark_card_arr = np.asarray(dark_card, dtype=np.uint8)
    assert _is_chart_region(dark_card_arr) is False
    assert _classify_box(320.0, 160.0, canvas_area, dark_card_arr) == "CONTAINER"

    # Plain light card with a single horizontal divider line must remain CONTAINER
    divider_card = Image.new("RGB", (320, 160), "#FFFFFF")
    ddraw = ImageDraw.Draw(divider_card)
    ddraw.rectangle([0, 0, 319, 159], outline="#E2E8F0", width=2)
    ddraw.line([(16, 80), (304, 80)], fill="#94A3B8", width=2)
    divider_arr = np.asarray(divider_card, dtype=np.uint8)
    assert _is_chart_region(divider_arr) is False
    assert _classify_box(320.0, 160.0, canvas_area, divider_arr) == "CONTAINER"


def test_text_heavy_card_with_six_or_more_ocr_regions_is_demoted_to_container() -> None:
    # Build a canvas containing a card with colored progress bars/pills that
    # would trigger _is_chart_region, plus 6 OCR text regions inside it.
    img = Image.new("RGB", (800, 600), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 420, 260], fill="#FFFFFF", outline="#CBD5E1", width=2)
    # Colored progress bars across rows inside the card
    draw.rectangle([60, 80, 340, 94], fill="#3B82F6")
    draw.rectangle([60, 130, 300, 144], fill="#10B981")
    draw.rectangle([60, 180, 260, 194], fill="#F59E0B")
    draw.rectangle([60, 220, 220, 234], fill="#EF4444")

    buf = BytesIO()
    img.save(buf, format="PNG")

    ocr_regions = [
        OCRRegion(
            text="Traffic Sources",
            bounds=BoundingBox(x=60, y=52, width=120, height=18),
            confidence=0.98,
        ),
        OCRRegion(
            text="Direct",
            bounds=BoundingBox(x=60, y=100, width=50, height=16),
            confidence=0.97,
        ),
        OCRRegion(
            text="42%",
            bounds=BoundingBox(x=350, y=100, width=40, height=16),
            confidence=0.97,
        ),
        OCRRegion(
            text="Organic",
            bounds=BoundingBox(x=60, y=150, width=60, height=16),
            confidence=0.97,
        ),
        OCRRegion(
            text="31%",
            bounds=BoundingBox(x=350, y=150, width=40, height=16),
            confidence=0.97,
        ),
        OCRRegion(
            text="Referral",
            bounds=BoundingBox(x=60, y=200, width=65, height=16),
            confidence=0.97,
        ),
    ]

    pipeline = VisionPipeline(
        detector=OpenCVContourDetector(),
        ocr_engine=MockOCREngine(regions=ocr_regions),
    )
    result = pipeline.extract(buf.getvalue())

    card_boxes = [
        el
        for el in result.elements
        if el.bounds.width >= 300 and el.bounds.height >= 180
    ]
    assert len(card_boxes) >= 1
    assert all(el.kind == "CONTAINER" for el in card_boxes)


def test_chart_rejects_disconnected_nav_icons_and_chrome_bands() -> None:
    # 1. Bottom nav bar with 5 disconnected icon islands (each < 25% of width)
    nav_img = Image.new("RGB", (400, 72), "#0F172A")
    ndraw = ImageDraw.Draw(nav_img)
    for cx in (40, 120, 200, 280, 360):
        ndraw.rounded_rectangle([cx - 12, 14, cx + 12, 42], radius=4, fill="#6366F1")
        ndraw.rectangle([cx - 18, 50, cx + 18, 60], fill="#94A3B8")
    nav_arr = np.asarray(nav_img, dtype=np.uint8)
    assert _is_chart_region(nav_arr) is False

    # 2. Even a real line chart patch positioned inside portrait bottom nav
    #    (y >= 0.85 * img_h) or top header (y <= 0.10 * img_h) is rejected as CHART
    chart_patch = _make_line_chart_patch(
        bg_hex="#0F172A",
        line_hex="#10B981",
        fill_hex="#103A35",
        border_hex="#1E293B",
        width=320,
        height=100,
    )
    assert _is_chart_region(chart_patch) is True
    assert (
        _classify_box(
            320.0,
            100.0,
            780.0 * 1688.0,
            chart_patch,
            x=40.0,
            y=1500.0,
            img_w=780,
            img_h=1688,
        )
        != "CHART"
    )
    assert (
        _classify_box(
            320.0,
            100.0,
            1440.0 * 900.0,
            chart_patch,
            x=850.0,
            y=80.0,
            img_w=1440,
            img_h=900,
        )
        != "CHART"
    )


def test_grid_tessellation_cells_forced_to_container_and_button_requires_contrast_or_child() -> None:
    # 3 rows x 4 cols of 100x50 calendar cells sharing edges (gap=0..1px)
    grid_boxes: list[tuple[int, int, int, int]] = []
    for r in range(3):
        for c in range(4):
            grid_boxes.append((80 + c * 101, 120 + r * 51, 100, 50))
    # Plus an unrelated standalone CTA button elsewhere
    grid_boxes.append((540, 20, 140, 38))

    marked = _mark_grid_cells(grid_boxes)
    assert marked == set(range(12))
    assert 12 not in marked

    # Button contrast/child guard in _classify_box
    flat_patch = np.full((38, 120, 3), (255, 255, 255), dtype=np.uint8)
    assert (
        _classify_box(
            120.0,
            38.0,
            1440.0 * 900.0,
            flat_patch,
            has_contrasting_fill=False,
            has_ocr_or_icon_child=False,
        )
        == "CONTAINER"
    )
    assert (
        _classify_box(
            120.0,
            38.0,
            1440.0 * 900.0,
            flat_patch,
            has_contrasting_fill=True,
            has_ocr_or_icon_child=False,
        )
        == "BUTTON"
    )
    assert (
        _classify_box(
            120.0,
            38.0,
            1440.0 * 900.0,
            flat_patch,
            has_contrasting_fill=False,
            has_ocr_or_icon_child=True,
        )
        == "BUTTON"
    )

    # End-to-end OpenCVContourDetector on a synthetic empty weekly calendar grid
    cal_img = Image.new("RGB", (600, 360), "#FFFFFF")
    cdraw = ImageDraw.Draw(cal_img)
    for r in range(3):
        for c in range(4):
            x1 = 60 + c * 102
            y1 = 80 + r * 52
            cdraw.rectangle([x1, y1, x1 + 101, y1 + 51], fill="#FFFFFF", outline="#CBD5E1", width=1)
    detected = OpenCVContourDetector().detect(cal_img)
    grid_dets = [
        el
        for el in detected
        if 85.0 <= el.bounds.width <= 115.0 and 40.0 <= el.bounds.height <= 62.0
    ]
    assert len(grid_dets) >= 4
    assert all(el.kind == "CONTAINER" for el in grid_dets)
    assert not any(el.kind in ("BUTTON", "INPUT") for el in detected)
