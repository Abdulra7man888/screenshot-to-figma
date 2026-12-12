from __future__ import annotations

import re
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from layout_solver.compiler import IRCompiler
from vision_pipeline.detector import OpenCVContourDetector, _is_circular_avatar
from vision_pipeline.models import BoundingBox, OCRRegion
from vision_pipeline.ocr import MockOCREngine
from vision_pipeline.pipeline import VisionPipeline
from vision_pipeline.vectorizer import vectorize_chart, vectorize_icon


def _make_chart_image(
    bg_hex: str,
    line_hex: str,
    fill_hex: str,
    border_hex: str,
    width: int = 320,
    height: int = 160,
    with_gridlines: bool = True,
) -> Image.Image:
    img = Image.new("RGB", (width, height), bg_hex)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, width - 1, height - 1], outline=border_hex, width=2)

    if with_gridlines:
        grid_hex = "#1E293B" if bg_hex == "#0F172A" else "#E2E8F0"
        for gy in (44, 82, 120):
            draw.line([(12, gy), (width - 12, gy)], fill=grid_hex, width=1)

    xs = np.linspace(16, width - 16, 48)
    ys = height * 0.55 - np.sin(np.linspace(0, 2.5 * np.pi, 48)) * (height * 0.24)
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)]

    area_poly = [
        (pts[0][0], float(height - 14)),
        *pts,
        (pts[-1][0], float(height - 14)),
    ]
    draw.polygon(area_poly, fill=fill_hex)
    draw.line(pts, fill=line_hex, width=3)
    return img


def test_vectorize_icon_produces_valid_svg_with_evenodd_path() -> None:
    # Draw a hollow emerald ring icon on a dark card background
    img = Image.new("RGB", (32, 32), "#0F172A")
    draw = ImageDraw.Draw(img)
    draw.ellipse([4, 4, 27, 27], outline="#10B981", width=4)
    patch = np.asarray(img, dtype=np.uint8)

    result = vectorize_icon(patch, (15, 23, 42))
    assert result is not None
    svg, fg_hex = result

    assert svg.startswith("<svg ")
    assert svg.endswith("</svg>")
    assert 'viewBox="0 0 32 32"' in svg
    assert 'fill-rule="evenodd"' in svg
    match = re.search(r'd="([^"]+)"', svg)
    assert match is not None
    assert len(match.group(1).strip()) > 10
    assert fg_hex == "#10B981"


def test_vectorize_dark_and_light_charts_produce_editable_svg_and_compile_to_vector() -> None:
    cases = [
        ("#0F172A", (15, 23, 42), "#10B981", "#103A35", "#1E293B"),
        ("#FFFFFF", (255, 255, 255), "#4F46E5", "#E0E7FF", "#E2E8F0"),
    ]

    for bg_hex, bg_rgb, line_hex, fill_hex, border_hex in cases:
        chart_img = _make_chart_image(bg_hex, line_hex, fill_hex, border_hex)
        patch = np.asarray(chart_img, dtype=np.uint8)

        svg = vectorize_chart(patch, bg_rgb)
        assert svg is not None
        assert svg.startswith("<svg ")
        assert svg.endswith("</svg>")
        assert "<linearGradient" in svg
        assert 'fill="url(#chart-area-grad)"' in svg
        assert f'stroke="{line_hex}"' in svg
        assert 'fill="none"' in svg
        assert 'stroke-width="2.5"' in svg
        assert "<line " in svg

        # End-to-end check: embed the chart inside a full canvas with an OCR
        # axis label and verify it compiles to IR type "VECTOR" (never "IMAGE")
        canvas_bg = "#020617" if bg_hex == "#0F172A" else "#F8FAFC"
        canvas = Image.new("RGB", (800, 500), canvas_bg)
        canvas.paste(chart_img, (80, 100))

        buf = BytesIO()
        canvas.save(buf, format="PNG")

        ocr = MockOCREngine(
            regions=[
                OCRRegion(
                    text="Jan",
                    bounds=BoundingBox(x=96, y=236, width=28, height=14),
                    confidence=0.97,
                )
            ]
        )
        extraction = VisionPipeline(
            detector=OpenCVContourDetector(),
            ocr_engine=ocr,
        ).extract(buf.getvalue())

        charts = [el for el in extraction.elements if el.kind == "CHART"]
        assert len(charts) >= 1
        assert charts[0].svg_path is not None
        assert charts[0].svg_path.startswith("<svg ")

        doc = IRCompiler().compile(extraction)

        def collect_nodes(node: dict) -> list[dict]:
            out = [node]
            for child in node.get("children", []):
                out.extend(collect_nodes(child))
            return out

        all_nodes = collect_nodes(doc["root"])
        vector_charts = [
            n
            for n in all_nodes
            if n["type"] == "VECTOR"
            and n.get("svgPath", "").startswith("<svg ")
            and n["bounds"]["width"] >= 200
        ]
        image_charts = [
            n
            for n in all_nodes
            if n["type"] == "IMAGE" and n["bounds"]["width"] >= 200
        ]
        text_labels = [
            n for n in all_nodes if n["type"] == "TEXT" and n["characters"] == "Jan"
        ]

        assert len(vector_charts) >= 1
        assert image_charts == []
        assert len(text_labels) == 1


def test_plain_solid_card_is_not_vectorized_as_chart() -> None:
    card = Image.new("RGB", (320, 160), "#0F172A")
    ImageDraw.Draw(card).rectangle([0, 0, 319, 159], outline="#1E293B", width=2)
    patch = np.asarray(card, dtype=np.uint8)

    assert vectorize_chart(patch, (15, 23, 42)) is None


def test_circular_avatar_detection_sets_half_diameter_corner_radius() -> None:
    canvas = Image.new("RGB", (200, 200), "#0F172A")
    draw = ImageDraw.Draw(canvas)
    # Multi-color circular avatar at (40, 40) size 64x64
    draw.ellipse([40, 40, 103, 103], fill="#E11D48")
    draw.ellipse([54, 52, 89, 87], fill="#FDE68A")
    arr = np.asarray(canvas, dtype=np.uint8)

    assert _is_circular_avatar(arr, 40, 40, 64, 64) is True


def test_chart_vectorizer_emits_bezier_dashed_gridlines_and_glowing_dot() -> None:
    img = Image.new("RGB", (360, 180), "#0C0F14")
    draw = ImageDraw.Draw(img)
    # Two horizontal dashed gridlines
    for gy in (50, 110):
        for gx in range(10, 350, 12):
            draw.line([(gx, gy), (gx + 5, gy)], fill="#242C3A", width=1)
    # Smooth emerald curve with highlight dot at peak
    xs = np.linspace(12, 348, 48)
    ys = 120.0 - np.sin(np.linspace(0, np.pi, 48)) * 75.0
    pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
    draw.line(pts, fill="#10B981", width=3)
    draw.ellipse([174, 39, 186, 51], fill="#10B981")

    svg = vectorize_chart(np.asarray(img, dtype=np.uint8), (12, 15, 20))
    assert svg is not None
    assert " C " in svg
    assert "stroke-dasharray" in svg
    assert "<circle " in svg


def test_timeline_connector_detection_and_vectorization() -> None:
    from vision_pipeline.detector import _extract_timeline_connectors
    from vision_pipeline.vectorizer import vectorize_timeline_connector

    canvas = Image.new("RGB", (300, 240), "#10141E")
    draw = ImageDraw.Draw(canvas)
    # Purple vertical dumbbell connector (●—|—●) at center x=150, y=80..150
    draw.ellipse([137, 80, 163, 106], fill="#6366F1")
    draw.line([(150, 93), (150, 137)], fill="#6366F1", width=3)
    draw.ellipse([137, 124, 163, 150], fill="#6366F1")
    arr = np.asarray(canvas, dtype=np.uint8)

    conns = _extract_timeline_connectors(arr, dpi_scale=1.0, existing_elements=[])
    assert len(conns) == 1
    b = conns[0].bounds
    patch = arr[int(b.y) : int(b.y2), int(b.x) : int(b.x2)]
    result = vectorize_timeline_connector(patch, (16, 20, 30))
    assert result is not None
    svg, color_hex = result
    assert color_hex == "#6366F1"
    assert svg.count("<circle ") == 4
    assert svg.count("<line ") == 1


def test_dimmed_modal_backdrop_and_ocr_spacing_normalization() -> None:
    from vision_pipeline.color_sampler import sample_canvas_background
    from vision_pipeline.ocr import _normalize_ocr_spacing

    # Portrait mobile modal: dimmed top #090C11, lower modal sheet #141822
    img = Image.new("RGB", (400, 800), "#141822")
    ImageDraw.Draw(img).rectangle([0, 0, 400, 180], fill="#090C11")
    assert sample_canvas_background(img) == "#090C11"

    assert _normalize_ocr_spacing("14:20PM") == "14:20 PM"
    assert _normalize_ocr_spacing("FX Rate Alert(USD/SAR)") == "FX Rate Alert (USD/SAR)"
