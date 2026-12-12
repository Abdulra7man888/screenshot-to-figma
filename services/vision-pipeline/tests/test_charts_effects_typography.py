from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from vision_pipeline.color_sampler import (
    detect_monospace_font,
    sample_drop_shadow,
    sample_linear_gradient,
    sample_text_styled_runs,
)
from vision_pipeline.models import BoundingBox
from vision_pipeline.vectorizer import (
    is_candlestick_chart_patch,
    is_donut_chart_patch,
    vectorize_candlestick_chart,
    vectorize_donut_chart,
)


def test_donut_chart_detection_and_native_svg_arc_reconstruction() -> None:
    img = Image.new("RGB", (200, 200), "#111622")
    draw = ImageDraw.Draw(img)
    # Draw 4 colored donut arcs (blue, emerald, amber, pink)
    box = [20, 20, 179, 179]
    draw.pieslice(box, start=0, end=120, fill="#6366F1")
    draw.pieslice(box, start=120, end=210, fill="#10B981")
    draw.pieslice(box, start=210, end=290, fill="#F59E0B")
    draw.pieslice(box, start=290, end=360, fill="#EC4899")
    # Hollow center
    draw.ellipse([52, 52, 147, 147], fill="#111622")

    patch = np.asarray(img, dtype=np.uint8)
    assert is_donut_chart_patch(patch, (17, 22, 34)) is True

    svg = vectorize_donut_chart(patch, (17, 22, 34))
    assert svg is not None
    assert svg.startswith("<svg ")
    assert svg.count("<path ") == 4
    assert " A " in svg


def test_candlestick_chart_detection_and_native_svg_reconstruction() -> None:
    img = Image.new("RGB", (360, 200), "#0C0F14")
    draw = ImageDraw.Draw(img)

    # Dashed green current-price horizontal line at y=70
    for x in range(8, 348, 12):
        draw.line([(x, 70), (x + 6, 70)], fill="#10B981", width=1)

    # Draw 12 alternating green & red candles with wicks
    candles = [
        (24, 90, 130, 75, 145, "#10B981"),
        (50, 80, 118, 65, 128, "#EF4444"),
        (76, 95, 135, 85, 150, "#10B981"),
        (102, 70, 110, 55, 122, "#10B981"),
        (128, 78, 125, 68, 138, "#EF4444"),
        (154, 100, 140, 88, 152, "#EF4444"),
        (180, 82, 120, 70, 132, "#10B981"),
        (206, 62, 102, 48, 115, "#10B981"),
        (232, 72, 112, 60, 124, "#EF4444"),
        (258, 86, 122, 76, 136, "#10B981"),
        (284, 66, 106, 52, 118, "#EF4444"),
        (310, 56, 96, 44, 108, "#10B981"),
    ]
    for cx, y1, y2, wy1, wy2, color in candles:
        draw.line([(cx + 4, wy1), (cx + 4, wy2)], fill=color, width=2)
        draw.rectangle([cx, y1, cx + 8, y2], fill=color)

    # Moving average purple line across candles
    ma_pts = [(24 + i * 26, int(105 - i * 2.5)) for i in range(12)]
    draw.line(ma_pts, fill="#6366F1", width=3)

    patch = np.asarray(img, dtype=np.uint8)
    assert is_candlestick_chart_patch(patch, (12, 15, 20)) is True

    svg = vectorize_candlestick_chart(patch, (12, 15, 20))
    assert svg is not None
    assert svg.startswith("<svg ")
    assert svg.count("<rect ") >= 10
    assert svg.count("<line ") >= 11
    assert "<path " in svg  # purple MA curve
    assert "stroke-dasharray" in svg  # dashed price line


def test_linear_gradient_extraction_and_solid_rejection() -> None:
    # Horizontal blue -> purple linear gradient (200x100) with white text center
    h, w = 100, 200
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    c1 = np.array([[[37.0, 99.0, 235.0]]], dtype=np.float32)  # #2563EB
    c2 = np.array([[[147.0, 51.0, 234.0]]], dtype=np.float32)  # #9333EA
    grad_arr = np.broadcast_to(c1 * (1.0 - xs) + c2 * xs, (h, w, 3)).astype(np.uint8).copy()
    # Add small white text outlier in center
    grad_arr[44:56, 70:130] = (255, 255, 255)

    hint = sample_linear_gradient(grad_arr)
    assert hint is not None
    assert len(hint.stops) == 3
    assert 80.0 <= hint.angle <= 100.0
    assert hint.stops[0].color != hint.stops[-1].color

    # Solid flat card must return None
    solid = np.full((100, 200, 3), (248, 250, 252), dtype=np.uint8)
    assert sample_linear_gradient(solid) is None


def test_drop_shadow_extraction_detects_blurred_shadow_and_rejects_flat() -> None:
    # Light gray canvas with an elevated white card casting a soft blurred bottom shadow
    canvas = Image.new("RGB", (300, 200), "#F8FAFC")
    shadow_layer = Image.new("RGBA", (300, 200), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow_layer)
    sdraw.rounded_rectangle([60, 44, 240, 144], radius=12, fill=(15, 23, 42, 60))
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=6))
    canvas.paste(shadow_layer, (0, 0), shadow_layer)
    ImageDraw.Draw(canvas).rounded_rectangle([60, 40, 240, 140], radius=12, fill="#FFFFFF")

    arr = np.asarray(canvas, dtype=np.uint8)
    ds = sample_drop_shadow(arr, BoundingBox(x=60, y=40, width=180, height=100))
    assert ds is not None
    assert ds.radius >= 4.0
    assert ds.offset_y >= 1.0
    assert 0.05 <= ds.opacity <= 0.30

    # Flat unshadowed card returns None
    flat_canvas = Image.new("RGB", (300, 200), "#F8FAFC")
    ImageDraw.Draw(flat_canvas).rounded_rectangle([60, 40, 240, 140], radius=12, fill="#FFFFFF")
    assert sample_drop_shadow(np.asarray(flat_canvas, dtype=np.uint8), BoundingBox(x=60, y=40, width=180, height=100)) is None


def test_mixed_color_text_styled_runs_and_monospace_detection() -> None:
    # Draw three differently colored horizontal word blocks representing
    # "Nov: $118,200 (+12.4%)" on white background
    img = Image.new("RGB", (180, 24), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    # Token 0 ("Nov:") in muted gray
    draw.rectangle([4, 6, 32, 18], fill="#64748B")
    # Token 1 ("$118,200") in dark slate
    draw.rectangle([44, 5, 108, 19], fill="#0F172A")
    # Token 2 ("(+12.4%)") in emerald green
    draw.rectangle([120, 6, 174, 18], fill="#10B981")

    runs = sample_text_styled_runs(
        np.asarray(img, dtype=np.uint8),
        np.array([255.0, 255.0, 255.0], dtype=np.float32),
        "Nov: $118,200 (+12.4%)",
        "#0F172A",
    )
    assert len(runs) >= 1
    assert any(r.color == "#10B981" for r in runs)

    # Evenly spaced monospace numeric glyphs ("98,409.50") -> JetBrains Mono
    mono_img = Image.new("RGB", (120, 22), "#0C0F14")
    mdraw = ImageDraw.Draw(mono_img)
    for idx in range(8):
        gx = 6 + idx * 14
        mdraw.rectangle([gx, 4, gx + 8, 18], fill="#10B981")
    assert (
        detect_monospace_font(
            np.asarray(mono_img, dtype=np.uint8),
            np.array([12.0, 15.0, 20.0], dtype=np.float32),
            "98,409.50",
        )
        == "JetBrains Mono"
    )
    assert (
        detect_monospace_font(
            np.asarray(mono_img, dtype=np.uint8),
            np.array([12.0, 15.0, 20.0], dtype=np.float32),
            "Monthly Revenue",
        )
        is None
    )


def test_monospace_detection_for_source_code_and_terminal_lines() -> None:
    # Evenly spaced monospace glyph strip representing code / CLI text
    code_img = Image.new("RGB", (220, 20), "#0D1117")
    cdraw = ImageDraw.Draw(code_img)
    for idx in range(16):
        gx = 6 + idx * 12
        cdraw.rectangle([gx, 4, gx + 7, 16], fill="#E6EDF3")
    code_arr = np.asarray(code_img, dtype=np.uint8)
    dark_bg = np.array([13.0, 17.0, 23.0], dtype=np.float32)

    for sample in (
        "const payload = jwt.verify(token);",
        "return sessionData;",
        "function verifySession() {",
        "// Session verification middleware",
        "$ npm run build",
        "> tsc --build",
        "if (!user) {",
    ):
        assert detect_monospace_font(code_arr, dark_bg, sample) == "JetBrains Mono"

    # Uneven proportional pitch (cv > 0.18) must return None even for code text
    prop_img = Image.new("RGB", (220, 20), "#0D1117")
    pdraw = ImageDraw.Draw(prop_img)
    x = 6
    for w, gap in [(2, 2), (2, 2), (2, 2), (16, 3), (16, 3), (2, 2), (2, 2), (16, 3)]:
        pdraw.rectangle([x, 4, x + w, 16], fill="#E6EDF3")
        x += w + gap
    assert (
        detect_monospace_font(
            np.asarray(prop_img, dtype=np.uint8),
            dark_bg,
            "const x = foo();",
        )
        is None
    )


def test_linear_gradient_rejects_low_delta_and_flat_calendar_cards() -> None:
    # 1. Very faint gradient with total_delta ~28 RGB (< 38.0) must return None
    h, w = 100, 160
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
    c1 = np.array([[[230.0, 235.0, 245.0]]], dtype=np.float32)
    c2 = np.array([[[246.0, 250.0, 255.0]]], dtype=np.float32)  # delta ≈ 24.1 RGB
    faint = np.broadcast_to(c1 * (1.0 - xs) + c2 * xs, (h, w, 3)).astype(np.uint8)
    assert sample_linear_gradient(faint) is None

    # 2. Flat pastel calendar event card with a solid top header stripe (non-monotonic / step-wise)
    cal_card = np.full((120, 102, 3), (239, 246, 255), dtype=np.uint8)
    cal_card[:28, :] = (191, 219, 254)  # step header
    assert sample_linear_gradient(cal_card) is None
