from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image, ImageDraw

from visual_verifier.renderer import PillowPreviewRenderer
from visual_verifier.repair import VisualVerifier


def _build_ground_truth_screenshot() -> bytes:
    img = Image.new("RGB", (400, 260), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    # Left card: white
    draw.rectangle([20, 20, 190, 240], fill="#FFFFFF")
    # Right card: blue (#2563EB)
    draw.rectangle([210, 20, 380, 240], fill="#2563EB")

    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _build_ir_with_wrong_right_card_color() -> dict:
    return {
        "version": "1.0",
        "canvas": {"width": 400, "height": 260, "backgroundColor": "#F8FAFC"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root",
            "type": "FRAME",
            "bounds": {"x": 0, "y": 0, "width": 400, "height": 260},
            "layoutMode": "HORIZONTAL",
            "itemSpacing": 20,
            "padding": {"top": 20, "right": 20, "bottom": 20, "left": 20},
            "fills": [{"type": "SOLID", "color": "#F8FAFC"}],
            "children": [
                {
                    "id": "left-card",
                    "name": "Left Card",
                    "type": "FRAME",
                    "bounds": {"x": 20, "y": 20, "width": 170, "height": 220},
                    "layoutMode": "NONE",
                    "fills": [{"type": "SOLID", "color": "#FFFFFF"}],
                    "children": [],
                },
                {
                    "id": "right-card",
                    "name": "Right Card",
                    "type": "FRAME",
                    "bounds": {"x": 210, "y": 20, "width": 170, "height": 220},
                    "layoutMode": "NONE",
                    # Deliberately wrong red background instead of #2563EB
                    "fills": [{"type": "SOLID", "color": "#EF4444"}],
                    "children": [],
                },
            ],
        },
    }


def test_verify_and_repair_fixes_only_mismatched_child_and_enforces_max_passes() -> None:
    original_bytes = _build_ground_truth_screenshot()
    broken_ir = _build_ir_with_wrong_right_card_color()

    verifier = VisualVerifier(
        renderer=PillowPreviewRenderer(),
        mismatch_threshold=0.05,
    )

    # Even if caller asks for max_passes=5, verifier strictly caps at 1 pass
    result = verifier.verify_and_repair(original_bytes, broken_ir, max_passes=5)

    assert result.passes_executed == 1
    assert result.improved is True
    assert result.repaired_node_ids == ["right-card"]
    assert result.final_ssim > result.initial_ssim
    assert result.final_lpips < result.initial_lpips
    assert result.final_ssim == pytest.approx(1.0)
    assert result.final_lpips == pytest.approx(0.0)

    # Verify right-card was repaired to #2563EB and left-card stayed #FFFFFF
    children = result.ir_doc["root"]["children"]
    assert children[0]["fills"][0]["color"] == "#FFFFFF"
    assert children[1]["fills"][0]["color"] == "#2563EB"


def test_verify_and_repair_respects_zero_passes() -> None:
    original_bytes = _build_ground_truth_screenshot()
    broken_ir = _build_ir_with_wrong_right_card_color()

    verifier = VisualVerifier(
        renderer=PillowPreviewRenderer(),
        mismatch_threshold=0.05,
    )
    result = verifier.verify_and_repair(original_bytes, broken_ir, max_passes=0)

    assert result.passes_executed == 0
    assert result.improved is False
    assert result.repaired_node_ids == []
    assert result.ir_doc["root"]["children"][1]["fills"][0]["color"] == "#EF4444"


def test_repair_preserves_text_ink_color_and_bordered_card_interior_fill() -> None:
    # White card with 2px dark-gray border and dark text inside
    img = Image.new("RGB", (320, 180), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 300, 160], fill="#FFFFFF", outline="#CBD5E1", width=2)
    draw.text((40, 50), "Revenue", fill="#0F172A")
    buf = BytesIO()
    img.save(buf, format="PNG")

    ir_doc = {
        "version": "1.0",
        "canvas": {"width": 320, "height": 180, "backgroundColor": "#F8FAFC"},
        "assets": {},
        "root": {
            "id": "root",
            "name": "Root",
            "type": "FRAME",
            "bounds": {"x": 0, "y": 0, "width": 320, "height": 180},
            "layoutMode": "NONE",
            "fills": [{"type": "SOLID", "color": "#F8FAFC"}],
            "children": [
                {
                    "id": "card",
                    "name": "Card",
                    "type": "FRAME",
                    "bounds": {"x": 20, "y": 20, "width": 280, "height": 140},
                    "layoutMode": "NONE",
                    "fills": [{"type": "SOLID", "color": "#EF4444"}],
                    "strokes": [{"color": "#CBD5E1", "weight": 2, "align": "INSIDE"}],
                    "children": [
                        {
                            "id": "title",
                            "name": "Revenue",
                            "type": "TEXT",
                            "bounds": {"x": 40, "y": 46, "width": 120, "height": 28},
                            "characters": "Revenue",
                            "fontFamily": "Inter",
                            "fontWeight": 600,
                            "fontSize": 20,
                            "color": "#0F172A",
                        }
                    ],
                }
            ],
        },
    }

    verifier = VisualVerifier(renderer=PillowPreviewRenderer(), mismatch_threshold=0.05)
    result = verifier.verify_and_repair(buf.getvalue(), ir_doc, max_passes=1)

    card = result.ir_doc["root"]["children"][0]
    title = card["children"][0]
    # Card fill must be repaired to interior #FFFFFF, NOT the #CBD5E1 border
    assert card["fills"][0]["color"] == "#FFFFFF"
    # Text ink color must remain #0F172A, NEVER overwritten with #FFFFFF
    assert title["color"] == "#0F172A"
