from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from vision_pipeline.detector import (
    OpenCVContourDetector,
    _extract_divider_lines,
    _extract_filled_primitives,
)
from vision_pipeline.ocr import NoOpOCR
from vision_pipeline.pipeline import VisionPipeline


def test_detects_horizontal_and_vertical_1px_dividers_light_and_dark() -> None:
    cases = [
        ("#FFFFFF", "#E2E8F0"),  # light-mode subtle divider
        ("#0F172A", "#1E293B"),  # dark-mode subtle divider
    ]

    for bg_hex, div_hex in cases:
        img = Image.new("RGB", (480, 320), bg_hex)
        draw = ImageDraw.Draw(img)
        # 1px horizontal divider (width=360)
        draw.line([(60, 100), (420, 100)], fill=div_hex, width=1)
        # 1px vertical sidebar divider (height=240)
        draw.line([(160, 40), (160, 280)], fill=div_hex, width=1)

        arr = np.asarray(img, dtype=np.uint8)
        dividers = _extract_divider_lines(arr)

        horiz = [
            d
            for d in dividers
            if d.bounds.height <= 3.0 and d.bounds.width >= 300.0
        ]
        vert = [
            d
            for d in dividers
            if d.bounds.width <= 3.0 and d.bounds.height >= 200.0
        ]
        assert len(horiz) >= 1
        assert len(vert) >= 1
        assert horiz[0].corner_radius is None
        assert vert[0].corner_radius is None


def test_detects_filled_progress_bar_track_and_accent_fill_and_status_pill() -> None:
    img = Image.new("RGB", (520, 220), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    # Progress bar neutral track (200x8) with blue accent fill (120x8)
    draw.rounded_rectangle([40, 60, 240, 68], radius=4, fill="#E2E8F0")
    draw.rounded_rectangle([40, 60, 160, 68], radius=4, fill="#3B82F6")

    # Green status pill ("Active", 88x26)
    draw.rounded_rectangle([40, 120, 128, 146], radius=13, fill="#DCFCE7")

    arr = np.asarray(img, dtype=np.uint8)
    primitives = _extract_filled_primitives(arr, (255, 255, 255))

    bars = [
        p
        for p in primitives
        if p.kind == "CONTAINER"
        and 4.0 <= p.bounds.height <= 16.0
        and p.bounds.width >= 80.0
    ]
    # Both full track (~200px) and narrower accent fill (~120px) are extracted
    assert any(b.bounds.width >= 180.0 for b in bars)
    assert any(100.0 <= b.bounds.width <= 140.0 for b in bars)
    assert all(b.corner_radius is not None and b.corner_radius > 0 for b in bars)

    pills = [
        p
        for p in primitives
        if p.kind == "BUTTON"
        and 20.0 <= p.bounds.height <= 34.0
        and 70.0 <= p.bounds.width <= 105.0
    ]
    assert len(pills) >= 1

    # Verify both track and nested accent fill survive full VisionPipeline NMS + containment
    buf = BytesIO()
    img.save(buf, format="PNG")
    result = VisionPipeline(
        detector=OpenCVContourDetector(),
        ocr_engine=NoOpOCR(),
    ).extract(buf.getvalue())

    out_bars = [
        el
        for el in result.elements
        if el.kind == "CONTAINER"
        and 4.0 <= el.bounds.height <= 16.0
        and el.bounds.width >= 80.0
    ]
    assert any(b.bounds.width >= 180.0 for b in out_bars)
    assert any(100.0 <= b.bounds.width <= 140.0 for b in out_bars)


def test_detects_bordered_input_field_distinct_from_solid_button() -> None:
    img = Image.new("RGB", (600, 220), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    # Bordered white search input field (260x38, aspect ~6.8)
    draw.rounded_rectangle(
        [40, 40, 300, 78],
        radius=8,
        fill="#FFFFFF",
        outline="#CBD5E1",
        width=2,
    )

    # Solid blue primary CTA button (160x38, aspect ~4.2)
    draw.rounded_rectangle(
        [340, 40, 500, 78],
        radius=8,
        fill="#2563EB",
    )

    elements = OpenCVContourDetector().detect(img)
    inputs = [el for el in elements if el.kind == "INPUT"]
    buttons = [el for el in elements if el.kind == "BUTTON"]

    assert any(
        230.0 <= el.bounds.width <= 280.0 and 30.0 <= el.bounds.height <= 46.0
        for el in inputs
    )
    assert any(
        140.0 <= el.bounds.width <= 180.0 and 30.0 <= el.bounds.height <= 46.0
        for el in buttons
    )
