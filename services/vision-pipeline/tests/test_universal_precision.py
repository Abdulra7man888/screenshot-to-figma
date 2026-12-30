from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vision_pipeline.color_sampler import (
    detect_text_decoration,
    estimate_font_weight_hint,
    sample_region_colors,
)
from vision_pipeline.detector import (
    _estimate_corner_radius,
    _estimate_dpi_scale,
    _is_2d_illustration_banner,
    _is_chart_region,
    _is_circular_avatar,
)
from vision_pipeline.models import BoundingBox, OCRRegion
from vision_pipeline.nms import class_aware_nms
from vision_pipeline.models import DetectedElement
from vision_pipeline.ocr import RapidOCREngine, _normalize_ocr_spacing
from vision_pipeline.pipeline import VisionPipeline


def test_normalize_ocr_spacing_compound_duration_dates_and_times() -> None:
    assert _normalize_ocr_spacing("6h30m") == "6h 30m"
    assert _normalize_ocr_spacing("Today,Dec 14") == "Today, Dec 14"
    assert _normalize_ocr_spacing("Dec 14,2026") == "Dec 14, 2026"
    assert _normalize_ocr_spacing("11:00-PM") == "11:00 PM"
    assert _normalize_ocr_spacing("5:00PM4") == "5:00 PM"
    assert _normalize_ocr_spacing("$128,450") == "$128,450"
    assert _normalize_ocr_spacing("PulseAI") == "PulseAI"


def test_char_box_ink_valley_restores_spaces_and_splits_leading_icon() -> None:
    # Draw "Q   Search..." where 'Q' at x=8 is a detached magnifier glyph
    img = Image.new("RGB", (220, 36), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.ellipse([8, 11, 18, 21], outline="#64748B", width=2)
    draw.line([(17, 20), (21, 24)], fill="#64748B", width=2)
    draw.text((34, 12), "Search", fill="#64748B", font=font)

    arr = np.asarray(img, dtype=np.uint8)
    poly = [[6.0, 9.0], [72.0, 9.0], [72.0, 26.0], [6.0, 26.0]]
    char_tokens = ["Q", "S", "e", "a", "r", "c", "h"]
    xs = [8.0, 34.0, 40.0, 46.0, 52.0, 58.0, 64.0]
    char_boxes = [
        [[cx, 10.0], [cx + 6.0, 10.0], [cx + 6.0, 24.0], [cx, 24.0]]
        for cx in xs
    ]

    engine = RapidOCREngine(client=lambda _a: ([[poly, "QSearch", 0.96, char_boxes, char_tokens, "en"]], [0.01]))
    cleaned, adj_poly = engine._reconstruct_from_char_boxes(
        arr, poly, "QSearch", char_boxes, char_tokens
    )
    assert cleaned == "Search"
    # Left x1 tightened past the detached magnifier icon so the icon is never swallowed
    assert min(pt[0] for pt in adj_poly) >= 30.0


def test_detect_text_decoration_identifies_strikethrough_and_clean_text() -> None:
    font = ImageFont.load_default()
    bg = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    plain_img = Image.new("RGB", (90, 22), "#FFFFFF")
    ImageDraw.Draw(plain_img).text((6, 5), "11:00 PM", fill="#94A3B8", font=font)
    assert detect_text_decoration(np.asarray(plain_img, dtype=np.uint8), bg, "11:00 PM") is None

    strike_img = plain_img.copy()
    sdraw = ImageDraw.Draw(strike_img)
    sdraw.line([(5, 11), (62, 11)], fill="#94A3B8", width=1)
    assert (
        detect_text_decoration(np.asarray(strike_img, dtype=np.uint8), bg, "11:00 PM")
        == "STRIKETHROUGH"
    )


def test_psf_deconvolved_font_weight_separates_regular_and_bold() -> None:
    reg_font_path = r"C:\Windows\Fonts\segoeui.ttf"
    bold_font_path = r"C:\Windows\Fonts\segoeuib.ttf"
    try:
        reg_font = ImageFont.truetype(reg_font_path, 15)
        bold_font = ImageFont.truetype(bold_font_path, 15)
    except OSError:
        return

    bg = np.array([255.0, 255.0, 255.0], dtype=np.float32)
    reg_img = Image.new("RGB", (140, 28), "#FFFFFF")
    ImageDraw.Draw(reg_img).text((6, 4), "Available Courts", fill="#0F172A", font=reg_font)
    w_reg = estimate_font_weight_hint(
        np.asarray(reg_img, dtype=np.uint8), bg, 18.0, text="Available Courts"
    )

    bold_img = Image.new("RGB", (140, 28), "#FFFFFF")
    ImageDraw.Draw(bold_img).text((6, 4), "Available Courts", fill="#0F172A", font=bold_font)
    w_bold = estimate_font_weight_hint(
        np.asarray(bold_img, dtype=np.uint8), bg, 18.0, text="Available Courts"
    )

    assert w_reg <= 500
    assert w_bold >= 600
    assert w_bold > w_reg


def test_circular_avatar_accepts_circle_and_rejects_large_rounded_card() -> None:
    img = Image.new("RGB", (320, 320), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    # True 36x36 circular avatar at (20, 20)
    draw.ellipse([20, 20, 56, 56], fill="#3B82F6")
    # Large 248x208 rounded-rectangle hero card (radius=16) at (40, 80)
    draw.rounded_rectangle([40, 80, 288, 288], radius=16, fill="#FFFFFF")

    arr = np.asarray(img, dtype=np.uint8)
    assert _is_circular_avatar(arr, 20, 20, 36, 36, dpi_scale=1.0) is True
    assert _is_circular_avatar(arr, 40, 80, 248, 208, dpi_scale=1.0) is False

    est_r = _estimate_corner_radius(arr, 40, 80, 248, 208, dpi_scale=1.0)
    assert 10.0 <= est_r <= 22.0


def test_antialiasing_perimeter_blend_does_not_emit_false_stroke() -> None:
    # Render a crisp high-res blue pill on white and downsample 4x with Lanczos AA
    hi = Image.new("RGB", (480, 144), "#FFFFFF")
    ImageDraw.Draw(hi).rounded_rectangle([32, 24, 448, 120], radius=48, fill="#2563EB")
    lo = hi.resize((120, 36), Image.Resampling.LANCZOS)

    sampled = sample_region_colors(
        lo,
        BoundingBox(x=8.0, y=6.0, width=104.0, height=24.0),
        full_arr=np.asarray(lo, dtype=np.uint8),
    )
    assert sampled.stroke_hex is None


def test_2d_illustration_banner_is_rejected_by_1d_line_chart_detector() -> None:
    # Perspective 2D court illustration: rich gradient sky + perspective court + yellow ball
    img = Image.new("RGB", (248, 108), "#1D4ED8")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 56, 248, 108], fill="#2563EB")
    draw.polygon([(24, 104), (72, 60), (186, 60), (232, 104)], fill="#3B82F6", outline="#E2E8F0")
    draw.line([(124, 60), (124, 104)], fill="#FFFFFF", width=2)
    draw.line([(36, 76), (220, 76)], fill="#F8FAFC", width=2)
    draw.ellipse([156, 26, 178, 48], fill="#FACC15")

    patch = np.asarray(img, dtype=np.uint8)
    assert _is_2d_illustration_banner(patch, dpi_scale=1.0) is True
    assert _is_chart_region(patch, dpi_scale=1.0) is False


def test_concentric_button_border_duplicate_collapsed_by_nms() -> None:
    outer = DetectedElement(
        id="btn-outer",
        kind="BUTTON",
        bounds=BoundingBox(x=40.0, y=100.0, width=80.0, height=30.0),
        confidence=0.90,
    )
    inner = DetectedElement(
        id="btn-inner",
        kind="CONTAINER",
        bounds=BoundingBox(x=41.0, y=101.0, width=78.0, height=28.0),
        confidence=0.85,
    )
    kept = class_aware_nms([outer, inner])
    assert len(kept) == 1
    assert kept[0].id == "btn-outer"


def test_dpi_scale_detects_sub_1x_mobile_and_pipeline_respects_deterministic_mode() -> None:
    small_ocr = [
        OCRRegion(text="9:41", bounds=BoundingBox(x=18, y=12, width=22, height=9), confidence=0.95),
        OCRRegion(text="Courts", bounds=BoundingBox(x=18, y=80, width=42, height=11), confidence=0.96),
        OCRRegion(text="Explore", bounds=BoundingBox(x=24, y=1090, width=34, height=8), confidence=0.94),
    ]
    ui_scale = _estimate_dpi_scale(297, 1140, small_ocr)
    assert 0.55 <= ui_scale <= 0.90

    img = Image.new("RGB", (320, 200), "#F8FAFC")
    ImageDraw.Draw(img).rounded_rectangle([20, 20, 300, 180], radius=12, fill="#FFFFFF")
    buf = BytesIO()
    img.save(buf, format="PNG")

    vp = VisionPipeline()
    det_res = vp.extract(buf.getvalue(), mode="deterministic")
    hyb_res = vp.extract(buf.getvalue(), mode="hybrid")
    assert det_res.image_width == 320
    assert hyb_res.image_width == 320
