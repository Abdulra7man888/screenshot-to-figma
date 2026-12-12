from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from vision_pipeline.detector import (
    _extract_grouped_micro_icons,
    _trim_canvas_bleed,
)
from vision_pipeline.icon_matcher import match_lucide_icon


def test_matches_crisp_lucide_plus_and_bar_chart_icons() -> None:
    # Draw a clean blue "+" icon on a light circle background
    plus_img = Image.new("RGB", (48, 48), "#EEF2FF")
    draw = ImageDraw.Draw(plus_img)
    draw.line([(24, 10), (24, 38)], fill="#2563EB", width=4)
    draw.line([(10, 24), (38, 24)], fill="#2563EB", width=4)

    res = match_lucide_icon(np.asarray(plus_img, dtype=np.uint8), (238, 242, 255))
    assert res is not None
    assert res.icon_name == "plus"
    assert 'viewBox="0 0 24 24"' in res.svg_markup
    assert 'stroke="#2563EB"' in res.svg_markup

    # Draw a 3-bar analytics icon on white background
    bars_img = Image.new("RGB", (48, 48), "#FFFFFF")
    bdraw = ImageDraw.Draw(bars_img)
    bdraw.line([(12, 40), (12, 28)], fill="#64748B", width=4)
    bdraw.line([(24, 40), (24, 8)], fill="#64748B", width=4)
    bdraw.line([(36, 40), (36, 20)], fill="#64748B", width=4)

    bres = match_lucide_icon(np.asarray(bars_img, dtype=np.uint8), (255, 255, 255))
    assert bres is not None
    assert bres.icon_name == "bar-chart-2"


def test_solid_filled_logo_is_not_replaced_by_lucide_stroke_template() -> None:
    solid_img = Image.new("RGB", (48, 48), "#0C0F14")
    ImageDraw.Draw(solid_img).ellipse([4, 4, 43, 43], fill="#F97316")
    res = match_lucide_icon(np.asarray(solid_img, dtype=np.uint8), (12, 15, 20))
    assert res is None


def test_trim_canvas_bleed_recovers_true_card_width_when_touching_bottom_divider() -> None:
    # Dark canvas (400x160) with centered card at x=40..360 whose bottom edge
    # touches a full-width horizontal divider at y=140.
    img = Image.new("RGB", (400, 160), "#0C0F14")
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 20, 359, 138], fill="#151822", outline="#242B38", width=2)
    draw.line([(0, 140), (399, 140)], fill="#242B38", width=2)

    tx, ty, tw, th = _trim_canvas_bleed(
        np.asarray(img, dtype=np.uint8), 0, 20, 400, 122, (12, 15, 20)
    )
    assert 38 <= tx <= 42
    assert 316 <= tw <= 324


def test_grouped_micro_icons_recovers_multi_bar_analytics_icon() -> None:
    img = Image.new("RGB", (240, 120), "#FFFFFF")
    draw = ImageDraw.Draw(img)
    # Three thin vertical bars (width=3 each, below min_width=16 individually)
    draw.rectangle([100, 56, 102, 74], fill="#64748B")
    draw.rectangle([109, 44, 111, 74], fill="#64748B")
    draw.rectangle([118, 50, 120, 74], fill="#64748B")

    found = _extract_grouped_micro_icons(
        np.asarray(img, dtype=np.uint8), dpi_scale=1.0, existing_boxes=[]
    )
    assert any(
        94.0 <= el.bounds.x <= 104.0 and 18.0 <= el.bounds.width <= 28.0
        for el in found
    )


def test_pixel_iou_gate_rejects_unrelated_custom_logo_from_lucide_templates() -> None:
    # Draw a custom asymmetric apple-like emblem on dark card background
    img = Image.new("RGB", (48, 48), "#151822")
    draw = ImageDraw.Draw(img)
    draw.ellipse([10, 14, 28, 38], fill="#FFFFFF")
    draw.ellipse([20, 14, 38, 38], fill="#FFFFFF")
    draw.ellipse([30, 18, 42, 30], fill="#151822")  # bite cutout
    draw.line([(24, 14), (28, 6)], fill="#FFFFFF", width=3)

    res = match_lucide_icon(np.asarray(img, dtype=np.uint8), (21, 24, 34))
    assert res is None


def test_bezier_vectorizer_emits_smooth_cubic_curves_for_curved_icon() -> None:
    from vision_pipeline.vectorizer import vectorize_icon

    img = Image.new("RGB", (40, 40), "#0F172A")
    ImageDraw.Draw(img).ellipse([6, 6, 33, 33], outline="#38BDF8", width=4)
    res = vectorize_icon(np.asarray(img, dtype=np.uint8), (15, 23, 42))
    assert res is not None
    svg, fg_hex = res
    assert " C " in svg
    assert fg_hex == "#38BDF8"
