from __future__ import annotations

from layout_solver.compiler import IRCompiler, compute_auto_layout_coverage
from layout_solver.models import (
    BoundingBox,
    DetectedElement,
    SampledColors,
    VisionExtractionResult,
)
from layout_solver.vlm_grouper import HeuristicSemanticGrouper


def _color(bg: str, fg: str = "#0F172A") -> SampledColors:
    return SampledColors(background_hex=bg, foreground_hex=fg)


def test_xy_cut_synthesizes_nested_subcolumn_in_list_row() -> None:
    """
    A list card with [Left Icon Badge] + [Stacked Title / Subtitle] + [Right Pill]
    must decompose into HORIZONTAL Auto Layout with a nested VERTICAL sub-column
    instead of falling back to layoutMode == NONE.
    """
    extraction = VisionExtractionResult(
        image_width=360,
        image_height=120,
        canvas_background_hex="#F8FAFC",
        root_element_ids=["row-card"],
        elements=[
            DetectedElement(
                id="row-card",
                kind="CONTAINER",
                bounds=BoundingBox(x=16, y=16, width=328, height=76),
                confidence=0.95,
                corner_radius=12.0,
                colors=_color("#FFFFFF"),
                children_ids=["left-badge", "row-title", "row-subtitle", "right-pill"],
            ),
            DetectedElement(
                id="left-badge",
                kind="CONTAINER",
                bounds=BoundingBox(x=28, y=34, width=40, height=40),
                confidence=0.95,
                corner_radius=10.0,
                colors=_color("#EFF6FF"),
                parent_id="row-card",
            ),
            DetectedElement(
                id="row-title",
                kind="TEXT",
                bounds=BoundingBox(x=80, y=34, width=110, height=18),
                confidence=0.95,
                text="Court 1 - Indoor",
                font_size_hint=14.0,
                font_weight_hint=600,
                colors=_color("#FFFFFF", "#0F172A"),
                parent_id="row-card",
            ),
            DetectedElement(
                id="row-subtitle",
                kind="TEXT",
                bounds=BoundingBox(x=80, y=56, width=130, height=14),
                confidence=0.95,
                text="Panoramic Glass • AC",
                font_size_hint=11.0,
                font_weight_hint=400,
                colors=_color("#FFFFFF", "#64748B"),
                parent_id="row-card",
            ),
            DetectedElement(
                id="right-pill",
                kind="BUTTON",
                bounds=BoundingBox(x=256, y=42, width=72, height=24),
                confidence=0.95,
                corner_radius=12.0,
                colors=_color("#DCFCE7", "#15803D"),
                parent_id="row-card",
            ),
        ],
    )

    semantics = HeuristicSemanticGrouper().group(extraction)
    compiled = IRCompiler().compile_with_metrics(extraction, semantics)
    coverage, _, _ = compute_auto_layout_coverage(compiled.document)
    assert coverage == 100.0

    row_card = compiled.document["root"]["children"][0]
    assert row_card["layoutMode"] == "HORIZONTAL"

    def _collect_vertical_subframes(node: dict) -> list[dict]:
        found = []
        for ch in node.get("children") or []:
            if isinstance(ch, dict) and ch.get("type") == "FRAME":
                if ch.get("layoutMode") == "VERTICAL":
                    found.append(ch)
                found.extend(_collect_vertical_subframes(ch))
        return found

    sub_frames = _collect_vertical_subframes(row_card)
    assert len(sub_frames) == 1
    assert len(sub_frames[0]["children"]) == 2


def test_shared_baseline_vertical_bar_chart_groups_short_and_tall_bars_into_row() -> None:
    """
    7 equal-width bars sharing bottom baseline y2=180 (even when tallest/shortest > 5x)
    must group into a single HORIZONTAL row aligned at MAX (bottom baseline).
    """
    heights = [36.0, 52.0, 12.0, 72.0, 44.0, 64.0, 28.0]  # max/min = 6.0x!
    bars = [
        DetectedElement(
            id=f"bar-{i}",
            kind="CONTAINER",
            bounds=BoundingBox(
                x=28.0 + i * 36.0,
                y=180.0 - h,
                width=20.0,
                height=h,
            ),
            confidence=0.95,
            corner_radius=4.0,
            colors=_color("#2563EB" if i == 3 else "#DBEAFE"),
            parent_id="chart-card",
        )
        for i, h in enumerate(heights)
    ]
    extraction = VisionExtractionResult(
        image_width=300,
        image_height=220,
        canvas_background_hex="#F8FAFC",
        root_element_ids=["chart-card"],
        elements=[
            DetectedElement(
                id="chart-card",
                kind="CONTAINER",
                bounds=BoundingBox(x=16, y=16, width=268, height=188),
                confidence=0.95,
                corner_radius=14.0,
                colors=_color("#FFFFFF"),
                children_ids=["chart-title", *[f"bar-{i}" for i in range(len(heights))]],
            ),
            DetectedElement(
                id="chart-title",
                kind="TEXT",
                bounds=BoundingBox(x=28, y=28, width=120, height=18),
                confidence=0.95,
                text="Time on court",
                font_size_hint=14.0,
                font_weight_hint=600,
                colors=_color("#FFFFFF", "#0F172A"),
                parent_id="chart-card",
            ),
            *bars,
        ],
    )

    semantics = HeuristicSemanticGrouper().group(extraction)
    compiled = IRCompiler().compile_with_metrics(extraction, semantics)
    card = compiled.document["root"]["children"][0]
    assert card["layoutMode"] == "VERTICAL"

    bar_rows = [
        c
        for c in card["children"]
        if c["type"] == "FRAME"
        and c.get("layoutMode") == "HORIZONTAL"
        and len(c.get("children", [])) == 7
    ]
    assert len(bar_rows) == 1
    assert bar_rows[0]["counterAxisAlignItems"] == "MAX"
