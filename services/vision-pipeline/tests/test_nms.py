from __future__ import annotations

import pytest

from vision_pipeline.models import BoundingBox, DetectedElement
from vision_pipeline.nms import (
    build_containment_tree,
    class_aware_nms,
    compute_iou,
)


def test_compute_iou_cases() -> None:
    a = BoundingBox(x=0, y=0, width=100, height=100)
    assert compute_iou(a, a) == pytest.approx(1.0)

    disjoint = BoundingBox(x=200, y=200, width=50, height=50)
    assert compute_iou(a, disjoint) == 0.0

    # Half-overlapping 100x100 squares: inter = 5000, union = 15000 -> 1/3
    half = BoundingBox(x=50, y=0, width=100, height=100)
    assert compute_iou(a, half) == pytest.approx(1.0 / 3.0)


def test_class_aware_nms_suppresses_same_class_and_preserves_other_classes() -> None:
    elements = [
        DetectedElement(
            id="btn-high",
            kind="BUTTON",
            bounds=BoundingBox(x=10, y=10, width=120, height=40),
            confidence=0.95,
        ),
        DetectedElement(
            id="btn-low-dup",
            kind="BUTTON",
            bounds=BoundingBox(x=12, y=11, width=118, height=40),
            confidence=0.70,
        ),
        DetectedElement(
            id="text-inside-btn",
            kind="TEXT",
            bounds=BoundingBox(x=15, y=12, width=110, height=36),
            confidence=0.90,
            text="Submit",
        ),
    ]

    kept = class_aware_nms(elements, iou_threshold=0.5)
    kept_ids = {el.id for el in kept}
    assert kept_ids == {"btn-high", "text-inside-btn"}


def test_build_containment_tree_assigns_tightest_parent() -> None:
    outer_card = DetectedElement(
        id="card",
        kind="CONTAINER",
        bounds=BoundingBox(x=0, y=0, width=400, height=300),
        confidence=0.9,
    )
    inner_row = DetectedElement(
        id="row",
        kind="CONTAINER",
        bounds=BoundingBox(x=20, y=200, width=360, height=80),
        confidence=0.9,
    )
    button = DetectedElement(
        id="btn",
        kind="BUTTON",
        bounds=BoundingBox(x=40, y=215, width=120, height=44),
        confidence=0.9,
    )
    label = DetectedElement(
        id="lbl",
        kind="TEXT",
        bounds=BoundingBox(x=55, y=225, width=90, height=20),
        confidence=0.95,
        text="Save",
    )

    hierarchy, roots = build_containment_tree([outer_card, inner_row, button, label])
    by_id = {el.id: el for el in hierarchy}

    assert roots == ["card"]
    assert by_id["card"].parent_id is None
    assert by_id["card"].children_ids == ["row"]
    assert by_id["row"].parent_id == "card"
    assert by_id["row"].children_ids == ["btn"]
    assert by_id["btn"].parent_id == "row"
    assert by_id["btn"].children_ids == ["lbl"]
    assert by_id["lbl"].parent_id == "btn"


def test_build_containment_tree_parents_text_and_icon_at_70_percent_or_center_inside() -> None:
    card = DetectedElement(
        id="card",
        kind="CONTAINER",
        bounds=BoundingBox(x=20, y=100, width=300, height=120),
        confidence=0.92,
    )
    # Protrudes past right edge so overlap is ~0.75 (>= 0.70, < 0.85)
    edge_text = DetectedElement(
        id="edge-text",
        kind="TEXT",
        bounds=BoundingBox(x=260, y=120, width=80, height=20),
        confidence=0.95,
        text="$128,450",
    )
    # Protrudes past top edge so overlap is ~0.60 (< 0.70) but center (40, 102) is strictly inside card
    center_inside_icon = DetectedElement(
        id="edge-icon",
        kind="ICON",
        bounds=BoundingBox(x=28, y=90, width=24, height=24),
        confidence=0.9,
    )

    hierarchy, roots = build_containment_tree([card, edge_text, center_inside_icon])
    by_id = {el.id: el for el in hierarchy}

    assert roots == ["card"]
    assert by_id["edge-text"].parent_id == "card"
    assert by_id["edge-icon"].parent_id == "card"
    assert set(by_id["card"].children_ids) == {"edge-text", "edge-icon"}


def test_leaf_kinds_never_become_parents_of_containers() -> None:
    big_image = DetectedElement(
        id="img",
        kind="IMAGE",
        bounds=BoundingBox(x=0, y=0, width=400, height=300),
        confidence=0.9,
    )
    inner_card = DetectedElement(
        id="inner-card",
        kind="CONTAINER",
        bounds=BoundingBox(x=20, y=20, width=160, height=80),
        confidence=0.9,
    )

    hierarchy, roots = build_containment_tree([big_image, inner_card])
    by_id = {el.id: el for el in hierarchy}

    assert by_id["inner-card"].parent_id is None
    assert by_id["img"].children_ids == []
    assert set(roots) == {"img", "inner-card"}
