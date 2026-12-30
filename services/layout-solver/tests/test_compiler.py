from __future__ import annotations

import pytest

from layout_solver.compiler import IRCompiler
from layout_solver.models import (
    BoundingBox,
    DetectedElement,
    SampledColors,
    VisionExtractionResult,
)
from layout_solver.vlm_grouper import HeuristicSemanticGrouper, OpenAIVLMGrouper


def _build_full_page_extraction() -> VisionExtractionResult:
    return VisionExtractionResult(
        image_width=1200,
        image_height=760,
        canvas_background_hex="#F8FAFC",
        elements=[
            DetectedElement(
                id="nav",
                kind="CONTAINER",
                bounds=BoundingBox(x=0, y=0, width=1200, height=64),
                confidence=0.95,
                colors=SampledColors(
                    background_hex="#FFFFFF", foreground_hex="#0F172A"
                ),
                children_ids=["nav-brand", "nav-search-icon"],
            ),
            DetectedElement(
                id="nav-brand",
                kind="TEXT",
                bounds=BoundingBox(x=32, y=18, width=160, height=28),
                confidence=0.98,
                text="SnapFigma",
                colors=SampledColors(
                    background_hex="#FFFFFF", foreground_hex="#0F172A"
                ),
                parent_id="nav",
            ),
            DetectedElement(
                id="nav-search-icon",
                kind="ICON",
                bounds=BoundingBox(x=1144, y=20, width=24, height=24),
                confidence=0.9,
                colors=SampledColors(
                    background_hex="#64748B", foreground_hex="#FFFFFF"
                ),
                parent_id="nav",
            ),
            DetectedElement(
                id="hero",
                kind="CONTAINER",
                bounds=BoundingBox(x=120, y=104, width=960, height=320),
                confidence=0.94,
                colors=SampledColors(
                    background_hex="#FFFFFF", foreground_hex="#0F172A"
                ),
                children_ids=["hero-avatar", "hero-title", "hero-cta"],
            ),
            DetectedElement(
                id="hero-avatar",
                kind="IMAGE",
                bounds=BoundingBox(x=152, y=136, width=64, height=64),
                confidence=0.92,
                parent_id="hero",
            ),
            DetectedElement(
                id="hero-title",
                kind="TEXT",
                bounds=BoundingBox(x=152, y=220, width=420, height=36),
                confidence=0.97,
                text="Convert Screenshots to Figma",
                colors=SampledColors(
                    background_hex="#FFFFFF", foreground_hex="#0F172A"
                ),
                parent_id="hero",
            ),
            DetectedElement(
                id="hero-cta",
                kind="BUTTON",
                bounds=BoundingBox(x=152, y=280, width=180, height=44),
                confidence=0.95,
                text="Start Free",
                colors=SampledColors(
                    background_hex="#2563EB", foreground_hex="#FFFFFF"
                ),
                parent_id="hero",
            ),
        ],
        root_element_ids=["nav", "hero"],
    )


def test_end_to_end_compilation_produces_valid_ir_v1_with_high_auto_layout_coverage() -> None:
    extraction = _build_full_page_extraction()
    grouper = HeuristicSemanticGrouper()
    semantics = grouper.group(extraction)

    assert semantics.get("nav") is not None
    assert semantics.get("nav").role == "Navbar"  # type: ignore[union-attr]
    assert semantics.get("hero").role == "HeroCard"  # type: ignore[union-attr]
    assert semantics.get("hero-cta").role == "PrimaryButton"  # type: ignore[union-attr]
    # Unmatched icons must NOT fall back to heuristic search/menu/circle
    assert semantics.get("nav-search-icon").icon_library is None  # type: ignore[union-attr]
    assert semantics.get("nav-search-icon").icon_name is None  # type: ignore[union-attr]

    compiler = IRCompiler()
    result = compiler.compile_with_metrics(extraction, semantics)
    doc = result.document

    assert doc["version"] == "1.0"
    assert doc["canvas"] == {
        "width": 1200.0,
        "height": 760.0,
        "backgroundColor": "#F8FAFC",
    }
    assert doc["root"]["type"] == "FRAME"
    assert doc["root"]["layoutMode"] == "VERTICAL"
    assert result.auto_layout_coverage >= 80.0
    assert result.multi_child_frames >= 3
    assert result.auto_layout_frames == result.multi_child_frames

    # Verify IMAGE asset registration & cropBox
    assert "asset-hero-avatar" in doc["assets"]
    hero_node = doc["root"]["children"][1]
    avatar_node = hero_node["children"][0]
    assert avatar_node["type"] == "IMAGE"
    assert avatar_node["assetId"] == "asset-hero-avatar"
    assert avatar_node["cropBox"] == avatar_node["bounds"]
    assert avatar_node["scaleMode"] == "CROP"

    # Verify VECTOR node satisfies IR v1 source invariant via svgPath (never fake search/menu/circle)
    nav_node = doc["root"]["children"][0]
    assert nav_node["layoutMode"] == "HORIZONTAL"
    assert nav_node["primaryAxisAlignItems"] == "SPACE_BETWEEN"
    icon_node = nav_node["children"][1]
    assert icon_node["type"] == "VECTOR"
    assert "svgPath" in icon_node
    assert icon_node.get("iconName") is None

    # Verify TEXT node uses AUTO lineHeight
    brand_node = nav_node["children"][0]
    assert brand_node["type"] == "TEXT"
    assert brand_node["lineHeight"] == {"unit": "AUTO"}


def test_openai_vlm_grouper_fallback_and_strict_mode() -> None:
    extraction = _build_full_page_extraction()

    fallback_grouper = OpenAIVLMGrouper(api_key=None, fallback_to_heuristic=True)
    sem = fallback_grouper.group(extraction)
    assert sem.get("nav") is not None

    strict_grouper = OpenAIVLMGrouper(api_key=None, fallback_to_heuristic=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        strict_grouper.group(extraction)


def test_compiler_passes_through_card_strokes_and_corner_radius() -> None:
    extraction = VisionExtractionResult(
        image_width=400,
        image_height=240,
        canvas_background_hex="#F8FAFC",
        elements=[
            DetectedElement(
                id="kpi-card",
                kind="CONTAINER",
                bounds=BoundingBox(x=20, y=20, width=360, height=200),
                confidence=0.95,
                colors=SampledColors(
                    background_hex="#FFFFFF",
                    foreground_hex="#0F172A",
                    stroke_hex="#E2E8F0",
                ),
                stroke_hex="#E2E8F0",
                corner_radius=12.0,
            )
        ],
        root_element_ids=["kpi-card"],
    )

    doc = IRCompiler().compile(extraction)
    card_node = doc["root"]["children"][0]
    assert card_node["cornerRadius"] == 12.0
    assert card_node["strokes"] == [
        {"color": "#E2E8F0", "weight": 1, "align": "INSIDE"}
    ]


def test_compiler_emits_text_auto_resize_and_width_safe_font_size() -> None:
    extraction = VisionExtractionResult(
        image_width=400,
        image_height=300,
        canvas_background_hex="#0F172A",
        elements=[
            # Tight OCR box for single-line "Analytics" (9 chars, 54px wide, 20px tall)
            DetectedElement(
                id="nav-analytics",
                kind="TEXT",
                bounds=BoundingBox(x=20, y=20, width=54, height=20),
                confidence=0.98,
                text="Analytics",
                colors=SampledColors(
                    background_hex="#0F172A", foreground_hex="#F8FAFC"
                ),
            ),
            # Multi-line text with explicit newline
            DetectedElement(
                id="body-copy",
                kind="TEXT",
                bounds=BoundingBox(x=20, y=60, width=220, height=48),
                confidence=0.95,
                text="Line one\nLine two",
                colors=SampledColors(
                    background_hex="#0F172A", foreground_hex="#CBD5E1"
                ),
            ),
        ],
        root_element_ids=["nav-analytics", "body-copy"],
    )

    doc = IRCompiler().compile(extraction)
    by_id = {child["id"]: child for child in doc["root"]["children"]}

    analytics = by_id["nav-analytics"]
    assert analytics["textAutoResize"] == "WIDTH_AND_HEIGHT"
    # Width cap: 54 / (9 * 0.52) ≈ 11.54 (< height_based 14.0), clamped to >= 10.0
    assert 10.0 <= analytics["fontSize"] <= 12.0

    body = by_id["body-copy"]
    assert body["textAutoResize"] == "HEIGHT"


def test_compiler_syncs_button_symbol_label_and_vertical_column_fonts() -> None:
    extraction = VisionExtractionResult(
        image_width=400,
        image_height=400,
        canvas_background_hex="#0C0F14",
        elements=[
            # "+ New Rule" button where '+' OCR box is tiny vs 'New Rule'
            DetectedElement(
                id="btn-new",
                kind="BUTTON",
                bounds=BoundingBox(x=240, y=20, width=130, height=40),
                confidence=0.95,
                colors=SampledColors(background_hex="#4F46E5", foreground_hex="#FFFFFF"),
            ),
            DetectedElement(
                id="txt-plus",
                kind="TEXT",
                bounds=BoundingBox(x=256, y=34, width=12, height=12),
                confidence=0.92,
                text="+",
                colors=SampledColors(background_hex="#4F46E5", foreground_hex="#FFFFFF"),
            ),
            DetectedElement(
                id="txt-label",
                kind="TEXT",
                bounds=BoundingBox(x=276, y=30, width=80, height=20),
                confidence=0.97,
                text="New Rule",
                colors=SampledColors(background_hex="#4F46E5", foreground_hex="#FFFFFF"),
            ),
            # Right-aligned legend amounts in a vertical column with noisy box heights
            DetectedElement(
                id="amt-1",
                kind="TEXT",
                bounds=BoundingBox(x=280, y=120, width=80, height=26),
                confidence=0.97,
                text="$1,798",
                colors=SampledColors(background_hex="#0C0F14", foreground_hex="#FFFFFF"),
            ),
            DetectedElement(
                id="amt-2",
                kind="TEXT",
                bounds=BoundingBox(x=280, y=160, width=80, height=26),
                confidence=0.97,
                text="$1,027",
                colors=SampledColors(background_hex="#0C0F14", foreground_hex="#FFFFFF"),
            ),
            DetectedElement(
                id="amt-3",
                kind="TEXT",
                bounds=BoundingBox(x=295, y=200, width=65, height=34),
                confidence=0.97,
                text="$813",
                colors=SampledColors(background_hex="#0C0F14", foreground_hex="#FFFFFF"),
            ),
        ],
        root_element_ids=["btn-new", "amt-1", "amt-2", "amt-3"],
    )
    # Nest button texts inside btn-new
    extraction.elements[0].children_ids = ["txt-plus", "txt-label"]

    doc = IRCompiler().compile(extraction)

    def find_by_id(node: dict, target: str) -> dict | None:
        if node.get("id") == target:
            return node
        for c in node.get("children") or []:
            hit = find_by_id(c, target)
            if hit is not None:
                return hit
        return None

    plus_node = find_by_id(doc["root"], "txt-plus")
    label_node = find_by_id(doc["root"], "txt-label")
    assert plus_node is not None and label_node is not None
    # Standalone '+' inside a CTA button is upgraded to a crisp SVG vector icon
    # sized proportionally to the button label's cap height.
    assert plus_node["type"] == "VECTOR"
    assert "<line" in plus_node.get("svgPath", "")
    assert plus_node["bounds"]["height"] >= label_node["fontSize"] * 0.72

    a1 = find_by_id(doc["root"], "amt-1")
    a2 = find_by_id(doc["root"], "amt-2")
    a3 = find_by_id(doc["root"], "amt-3")
    assert a1 is not None and a2 is not None and a3 is not None
    assert a1["fontSize"] == a2["fontSize"] == a3["fontSize"]


def test_compiler_sets_rtl_right_alignment_for_arabic_text_nodes() -> None:
    extraction = VisionExtractionResult(
        image_width=400,
        image_height=200,
        canvas_background_hex="#FFFFFF",
        elements=[
            DetectedElement(
                id="ar-title",
                kind="TEXT",
                bounds=BoundingBox(x=180, y=20, width=180, height=28),
                confidence=0.96,
                text="إعدادات الحساب",
                colors=SampledColors(
                    background_hex="#FFFFFF", foreground_hex="#0F172A"
                ),
            ),
            DetectedElement(
                id="ar-mixed",
                kind="TEXT",
                bounds=BoundingBox(x=180, y=64, width=180, height=24),
                confidence=0.95,
                text="مفتاح API",
                colors=SampledColors(
                    background_hex="#FFFFFF", foreground_hex="#0F172A"
                ),
            ),
            DetectedElement(
                id="en-label",
                kind="TEXT",
                bounds=BoundingBox(x=20, y=110, width=140, height=20),
                confidence=0.98,
                text="Account Settings",
                colors=SampledColors(
                    background_hex="#FFFFFF", foreground_hex="#0F172A"
                ),
            ),
        ],
        root_element_ids=["ar-title", "ar-mixed", "en-label"],
    )

    doc = IRCompiler().compile(extraction)
    by_id = {c["id"]: c for c in doc["root"]["children"]}
    assert by_id["ar-title"].get("textAlignHorizontal") == "RIGHT"
    assert by_id["ar-mixed"].get("textAlignHorizontal") == "RIGHT"
    assert by_id["en-label"].get("textAlignHorizontal") != "RIGHT"
