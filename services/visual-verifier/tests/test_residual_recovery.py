from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw

from visual_verifier.renderer import PillowPreviewRenderer
from visual_verifier.repair import VisualVerifier


def _to_png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_residual_recovery_restores_missing_pill_circle_dot_and_improves_ssim() -> None:
    # Build a dark UI card screenshot containing:
    # 1. A subtle dark-red "Over" pill behind text
    # 2. A subtle dark circular icon badge behind a small vector icon
    # 3. A tiny white indicator dot (like numpad '.')
    img = Image.new("RGB", (400, 320), "#0C0F14")
    draw = ImageDraw.Draw(img)
    # Main card
    draw.rounded_rectangle([20, 20, 380, 290], radius=16, fill="#111622")
    # Missing dark-red pill behind "Over" text (x=60..136, y=52..82)
    draw.rounded_rectangle([60, 52, 136, 82], radius=15, fill="#351822")
    # Missing circular dark badge behind icon at center (100, 160), r=24
    draw.ellipse([76, 136, 124, 184], fill="#1F2739")
    # Small vector icon inside the circle
    draw.rectangle([92, 152, 108, 168], fill="#94A3B8")
    # Tiny white indicator dot (8x8) at bottom-left
    draw.ellipse([72, 240, 80, 248], fill="#FFFFFF")

    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 400.0, "height": 320.0, "backgroundColor": "#0C0F14"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root Canvas",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 400.0, "height": 320.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#0C0F14"}],
            "children": [
                {
                    "id": "card-1",
                    "name": "Card",
                    "type": "FRAME",
                    "bounds": {"x": 20.0, "y": 20.0, "width": 360.0, "height": 270.0},
                    "visible": True,
                    "opacity": 1.0,
                    "layoutMode": "NONE",
                    "cornerRadius": 16.0,
                    "fills": [{"type": "SOLID", "color": "#111622"}],
                    "children": [
                        {
                            "id": "txt-over",
                            "name": "Over",
                            "type": "TEXT",
                            "bounds": {"x": 76.0, "y": 59.0, "width": 44.0, "height": 16.0},
                            "visible": True,
                            "opacity": 1.0,
                            "characters": "Over",
                            "fontFamily": "Inter",
                            "fontWeight": 600,
                            "fontSize": 13.0,
                            "color": "#EF4444",
                        },
                        {
                            "id": "ico-1",
                            "name": "Icon",
                            "type": "VECTOR",
                            "bounds": {"x": 92.0, "y": 152.0, "width": 16.0, "height": 16.0},
                            "visible": True,
                            "opacity": 1.0,
                            "svgPath": '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16"><rect x="0" y="0" width="16" height="16" fill="#94A3B8"/></svg>',
                            "color": "#94A3B8",
                        },
                    ],
                }
            ],
        },
    }

    verifier = VisualVerifier(renderer=PillowPreviewRenderer())
    result = verifier.verify_and_repair(_to_png_bytes(img), ir_doc, max_passes=1)

    assert result.improved is True
    assert result.final_ssim > result.initial_ssim
    assert any(nid.startswith("res-pill-") for nid in result.repaired_node_ids)
    assert any(nid.startswith("res-circ-") for nid in result.repaired_node_ids)
    assert any(nid.startswith("res-dot-") for nid in result.repaired_node_ids)


def test_renderer_supports_linear_gradient_and_inline_svg_arcs() -> None:
    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 160.0, "height": 120.0, "backgroundColor": "#0C0F14"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 160.0, "height": 120.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#0C0F14"}],
            "children": [
                {
                    "id": "grad-card",
                    "name": "Card",
                    "type": "FRAME",
                    "bounds": {"x": 10.0, "y": 10.0, "width": 140.0, "height": 40.0},
                    "visible": True,
                    "opacity": 1.0,
                    "layoutMode": "NONE",
                    "cornerRadius": 12.0,
                    "fills": [
                        {
                            "type": "GRADIENT_LINEAR",
                            "angle": 90.0,
                            "stops": [
                                {"position": 0.0, "color": "#2563EB"},
                                {"position": 1.0, "color": "#10B981"},
                            ],
                        }
                    ],
                    "children": [],
                },
                {
                    "id": "donut",
                    "name": "Donut",
                    "type": "VECTOR",
                    "bounds": {"x": 50.0, "y": 60.0, "width": 50.0, "height": 50.0},
                    "visible": True,
                    "opacity": 1.0,
                    "svgPath": '<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50" viewBox="0 0 50 50"><circle cx="25" cy="25" r="18" fill="none" stroke="#6366F1" stroke-width="6"/></svg>',
                    "color": "#6366F1",
                },
            ],
        },
    }

    rendered = PillowPreviewRenderer().render(ir_doc)
    assert rendered.size == (160, 120)
    # Left end of gradient is blue, right end is emerald
    left_px = rendered.getpixel((20, 30))
    right_px = rendered.getpixel((140, 30))
    assert left_px[2] > left_px[1]  # more blue than green on left
    assert right_px[1] > right_px[2]  # more green than blue on right
    # Donut ring pixel at (25+18, 25) -> canvas (93, 85) is purple
    ring_px = rendered.getpixel((93, 85))
    assert ring_px[2] > 180


def test_modal_sheet_recovery_avoids_spurious_text_pills() -> None:
    # Portrait screen with dimmed top backdrop #090C11 and bottom modal sheet #141822
    img = Image.new("RGB", (300, 600), "#090C11")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 150, 300, 600], radius=24, fill="#141822")
    # Plain title text sitting directly on the modal sheet (no pill behind it!)
    draw.rectangle([40, 190, 180, 206], fill="#F8FAFC")

    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 300.0, "height": 600.0, "backgroundColor": "#090C11"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 300.0, "height": 600.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#090C11"}],
            "children": [
                {
                    "id": "title-txt",
                    "name": "Instant Swap",
                    "type": "TEXT",
                    "bounds": {"x": 40.0, "y": 190.0, "width": 140.0, "height": 16.0},
                    "visible": True,
                    "opacity": 1.0,
                    "characters": "Instant Swap",
                    "fontFamily": "Inter",
                    "fontSize": 16.0,
                    "fontWeight": 600,
                    "color": "#F8FAFC",
                }
            ],
        },
    }

    verifier = VisualVerifier(renderer=PillowPreviewRenderer())
    result = verifier.verify_and_repair(_to_png_bytes(img), ir_doc, max_passes=1)

    assert "res-sheet-0" in result.repaired_node_ids
    assert not any(nid.startswith("res-pill-") for nid in result.repaired_node_ids)
