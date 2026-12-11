from __future__ import annotations

import pytest

from layout_solver.auto_layout import infer_auto_layout, solve_layout_tree
from layout_solver.models import (
    BoundingBox,
    DetectedElement,
    VisionExtractionResult,
)


def test_horizontal_navbar_detects_space_between_and_center_align() -> None:
    navbar = BoundingBox(x=0, y=0, width=1200, height=64)
    logo = BoundingBox(x=24, y=16, width=120, height=32)
    cta = BoundingBox(x=1056, y=16, width=120, height=32)

    layout = infer_auto_layout(navbar, [logo, cta])
    assert layout.layout_mode == "HORIZONTAL"
    assert layout.primary_axis_align_items == "SPACE_BETWEEN"
    assert layout.counter_axis_align_items == "CENTER"
    assert layout.padding.left == pytest.approx(24.0)
    assert layout.padding.right == pytest.approx(24.0)
    assert layout.padding.top == pytest.approx(16.0)
    assert layout.padding.bottom == pytest.approx(16.0)


def test_vertical_card_stack_computes_uniform_spacing_and_padding() -> None:
    container = BoundingBox(x=0, y=0, width=400, height=360)
    card1 = BoundingBox(x=24, y=20, width=352, height=96)
    card2 = BoundingBox(x=24, y=132, width=352, height=96)
    card3 = BoundingBox(x=24, y=244, width=352, height=96)

    layout = infer_auto_layout(container, [card1, card2, card3])
    assert layout.layout_mode == "VERTICAL"
    assert layout.item_spacing == pytest.approx(16.0)
    assert layout.padding.top == pytest.approx(20.0)
    assert layout.padding.bottom == pytest.approx(20.0)
    assert layout.padding.left == pytest.approx(24.0)
    assert layout.padding.right == pytest.approx(24.0)


def test_overlapping_elements_fall_back_to_layout_mode_none() -> None:
    container = BoundingBox(x=0, y=0, width=300, height=200)
    box_a = BoundingBox(x=20, y=20, width=160, height=120)
    box_b = BoundingBox(x=80, y=50, width=160, height=120)

    layout = infer_auto_layout(container, [box_a, box_b])
    assert layout.layout_mode == "NONE"


def test_mixed_header_row_and_vertical_cards_synthesizes_row_wrapper() -> None:
    extraction = VisionExtractionResult(
        image_width=800,
        image_height=600,
        canvas_background_hex="#F8FAFC",
        elements=[
            DetectedElement(
                id="header-title",
                kind="TEXT",
                bounds=BoundingBox(x=40, y=32, width=220, height=32),
                confidence=0.95,
                text="Dashboard",
            ),
            DetectedElement(
                id="header-btn",
                kind="BUTTON",
                bounds=BoundingBox(x=620, y=32, width=140, height=32),
                confidence=0.92,
                text="New Item",
            ),
            DetectedElement(
                id="card-1",
                kind="CONTAINER",
                bounds=BoundingBox(x=40, y=96, width=720, height=180),
                confidence=0.9,
            ),
            DetectedElement(
                id="card-2",
                kind="CONTAINER",
                bounds=BoundingBox(x=40, y=300, width=720, height=180),
                confidence=0.9,
            ),
        ],
        root_element_ids=["header-title", "header-btn", "card-1", "card-2"],
    )

    root = solve_layout_tree(extraction)
    assert root.auto_layout is not None
    assert root.auto_layout.layout_mode == "VERTICAL"
    # Synthesized horizontal row wrapper + 2 cards = 3 direct children
    assert len(root.children) == 3
    row_wrapper = root.children[0]
    assert row_wrapper.synthetic is True
    assert row_wrapper.auto_layout is not None
    assert row_wrapper.auto_layout.layout_mode == "HORIZONTAL"
    assert row_wrapper.auto_layout.primary_axis_align_items == "SPACE_BETWEEN"
    assert [c.id for c in row_wrapper.children] == ["header-title", "header-btn"]


def test_layout_mode_none_sorts_children_back_to_front_z_order() -> None:
    # Overlapping siblings force layoutMode == "NONE" on root; ensure
    # FRAME (largest -> smallest) -> IMAGE -> VECTOR -> TEXT painting order.
    extraction = VisionExtractionResult(
        image_width=600,
        image_height=400,
        canvas_background_hex="#0F172A",
        elements=[
            DetectedElement(
                id="title-text",
                kind="TEXT",
                bounds=BoundingBox(x=40, y=40, width=180, height=24),
                confidence=0.98,
                text="Top Holdings",
            ),
            DetectedElement(
                id="coin-icon",
                kind="ICON",
                bounds=BoundingBox(x=40, y=80, width=24, height=24),
                confidence=0.9,
            ),
            DetectedElement(
                id="spark-chart",
                kind="IMAGE",
                bounds=BoundingBox(x=40, y=60, width=200, height=100),
                confidence=0.9,
            ),
            DetectedElement(
                id="small-card",
                kind="CONTAINER",
                bounds=BoundingBox(x=30, y=30, width=220, height=140),
                confidence=0.9,
            ),
            DetectedElement(
                id="large-card",
                kind="CONTAINER",
                bounds=BoundingBox(x=20, y=20, width=500, height=300),
                confidence=0.9,
            ),
        ],
        root_element_ids=[
            "title-text",
            "coin-icon",
            "spark-chart",
            "small-card",
            "large-card",
        ],
    )

    root = solve_layout_tree(extraction)
    assert root.auto_layout is not None
    assert root.auto_layout.layout_mode == "NONE"
    assert [c.id for c in root.children] == [
        "large-card",
        "small-card",
        "spark-chart",
        "coin-icon",
        "title-text",
    ]
