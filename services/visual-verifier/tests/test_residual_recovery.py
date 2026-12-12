from __future__ import annotations

from io import BytesIO

from PIL import Image, ImageDraw

from visual_verifier.renderer import PillowPreviewRenderer
from visual_verifier.repair import VisualVerifier
from visual_verifier.residual_recovery import recover_missing_residuals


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

    # Verify the recovered pill wraps and reparents the TEXT node with centered Auto Layout
    card_children = result.ir_doc["root"]["children"][0]["children"]
    pill = next(c for c in card_children if c["id"].startswith("res-pill-"))
    assert pill["layoutMode"] == "HORIZONTAL"
    assert pill["primaryAxisAlignItems"] == "CENTER"
    assert pill["counterAxisAlignItems"] == "CENTER"
    assert [ch["id"] for ch in pill["children"]] == ["txt-over"]
    assert all(c["id"] != "txt-over" for c in card_children)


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


def test_pill_recovery_rejects_low_contrast_and_continuous_diff_row_strips() -> None:
    # Dark IDE canvas (#0D1117) with:
    # 1. A subtle low-contrast highlight (#161B22, delta ~15 < 22) around "40"
    # 2. A high-contrast full-width red diff row (#3B1820, delta ~47 >= 22) behind "42"
    img = Image.new("RGB", (500, 160), "#0D1117")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([20, 20, 80, 44], radius=10, fill="#161B22")
    draw.rectangle([10, 80, 490, 108], fill="#3B1820")

    rend = Image.new("RGB", (500, 160), "#0D1117")
    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 500.0, "height": 160.0, "backgroundColor": "#0D1117"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 500.0, "height": 160.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#0D1117"}],
            "children": [
                {
                    "id": "ln-40",
                    "name": "40",
                    "type": "TEXT",
                    "bounds": {"x": 34.0, "y": 25.0, "width": 20.0, "height": 14.0},
                    "visible": True,
                    "opacity": 1.0,
                    "characters": "40",
                    "fontFamily": "JetBrains Mono",
                    "fontSize": 12.0,
                    "color": "#94A3B8",
                },
                {
                    "id": "ln-42",
                    "name": "42",
                    "type": "TEXT",
                    "bounds": {"x": 34.0, "y": 87.0, "width": 20.0, "height": 14.0},
                    "visible": True,
                    "opacity": 1.0,
                    "characters": "42",
                    "fontFamily": "JetBrains Mono",
                    "fontSize": 12.0,
                    "color": "#94A3B8",
                },
            ],
        },
    }

    recovered = recover_missing_residuals(img, rend, ir_doc)
    assert not any(nid.startswith("res-pill-") for nid in recovered)


def test_desktop_centered_modal_scrim_recovery_emits_scrim_beneath_modal() -> None:
    # Landscape desktop screenshot with dimmed #B3B3B2 perimeter (lum ~179)
    # framing a centered white modal card (width = 50% of 800 = 400px)
    img = Image.new("RGB", (800, 500), "#B3B3B2")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([200, 100, 600, 400], radius=12, fill="#FFFFFF")

    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 800.0, "height": 500.0, "backgroundColor": "#FFFFFF"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root Canvas",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 800.0, "height": 500.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#FFFFFF"}],
            "children": [
                {
                    "id": "bg-nav",
                    "name": "Navbar",
                    "type": "FRAME",
                    "bounds": {"x": 0.0, "y": 0.0, "width": 800.0, "height": 48.0},
                    "visible": True,
                    "opacity": 1.0,
                    "layoutMode": "NONE",
                    "fills": [{"type": "SOLID", "color": "#FFFFFF"}],
                    "children": [],
                },
                {
                    "id": "modal-card",
                    "name": "Payment Modal",
                    "type": "FRAME",
                    "bounds": {"x": 200.0, "y": 100.0, "width": 400.0, "height": 300.0},
                    "visible": True,
                    "opacity": 1.0,
                    "layoutMode": "NONE",
                    "cornerRadius": 12.0,
                    "fills": [{"type": "SOLID", "color": "#FFFFFF"}],
                    "children": [],
                },
            ],
        },
    }

    rend = PillowPreviewRenderer().render(ir_doc)
    recovered = recover_missing_residuals(img, rend, ir_doc)

    assert "res-scrim-0" in recovered
    root_children = ir_doc["root"]["children"]
    scrim_idx = next(i for i, c in enumerate(root_children) if c["id"] == "res-scrim-0")
    modal_idx = next(i for i, c in enumerate(root_children) if c["id"] == "modal-card")
    assert scrim_idx < modal_idx

    scrim = root_children[scrim_idx]
    assert scrim["type"] == "FRAME"
    assert scrim["opacity"] == 0.5
    assert scrim["fills"] == [{"type": "SOLID", "color": "#0F172A"}]
    assert scrim["bounds"] == {"x": 0.0, "y": 0.0, "width": 800.0, "height": 500.0}

    # Verify a normal bright-white landscape page (no dimmed perimeter) emits NO scrim
    bright_img = Image.new("RGB", (800, 500), "#FFFFFF")
    ImageDraw.Draw(bright_img).rounded_rectangle([200, 100, 600, 400], radius=12, fill="#F8FAFC")
    bright_doc = {
        "version": "1.0",
        "canvas": {"width": 800.0, "height": 500.0, "backgroundColor": "#FFFFFF"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root Canvas",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 800.0, "height": 500.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#FFFFFF"}],
            "children": [],
        },
    }
    bright_rec = recover_missing_residuals(bright_img, bright_img, bright_doc)
    assert "res-scrim-0" not in bright_rec


def test_light_bottom_sheet_recovery_and_edge_pill_rejection() -> None:
    # Portrait product screen with light-gray top backdrop (#D5D7DC) and crisp
    # white bottom sheet (#FFFFFF, delta ~68 RGB) with price text near left edge
    img = Image.new("RGB", (390, 844), "#D5D7DC")
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([0, 310, 390, 844], radius=24, fill="#FFFFFF")

    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 390.0, "height": 844.0, "backgroundColor": "#D5D7DC"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root Canvas",
            "type": "FRAME",
            "bounds": {"x": 0.0, "y": 0.0, "width": 390.0, "height": 844.0},
            "visible": True,
            "opacity": 1.0,
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#D5D7DC"}],
            "children": [
                {
                    "id": "price-txt",
                    "name": "$144.00 $180.00",
                    "type": "TEXT",
                    "bounds": {"x": 18.0, "y": 410.0, "width": 170.0, "height": 26.0},
                    "visible": True,
                    "opacity": 1.0,
                    "characters": "$144.00 $180.00",
                    "fontFamily": "Inter",
                    "fontSize": 22.0,
                    "fontWeight": 700,
                    "color": "#0F172A",
                }
            ],
        },
    }
    rend = PillowPreviewRenderer().render(ir_doc)
    recovered = recover_missing_residuals(img, rend, ir_doc)
    assert "res-sheet-0" in recovered
    assert not any(nid.startswith("res-pill-") for nid in recovered)
