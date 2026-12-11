from __future__ import annotations

from collections.abc import Sequence
from statistics import median
from typing import Any

from layout_solver.models import (
    AutoLayoutProps,
    BoundingBox,
    CounterAxisAlignItems,
    DetectedElement,
    PaddingBox,
    PrimaryAxisAlignItems,
    SolvedNode,
    VisionExtractionResult,
    normalize_extraction,
)


def _intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def _compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    inter = _intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0.0 else 0.0


def has_significant_overlap(
    boxes: Sequence[BoundingBox],
    iou_threshold: float = 0.15,
    min_box_overlap_threshold: float = 0.25,
) -> bool:
    """Return True if any pair of sibling boxes overlaps significantly."""
    n = len(boxes)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            inter = _intersection_area(a, b)
            if inter <= 0.0:
                continue
            if _compute_iou(a, b) >= iou_threshold:
                return True
            min_area = min(a.area, b.area)
            if min_area > 0.0 and (inter / min_area) >= min_box_overlap_threshold:
                return True
    return False


def _compute_padding(
    container: BoundingBox,
    children: Sequence[BoundingBox],
) -> PaddingBox:
    if not children:
        return PaddingBox()
    min_x = min(c.x for c in children)
    min_y = min(c.y for c in children)
    max_x2 = max(c.x2 for c in children)
    max_y2 = max(c.y2 for c in children)
    return PaddingBox(
        top=round(max(0.0, min_y - container.y), 2),
        right=round(max(0.0, container.x2 - max_x2), 2),
        bottom=round(max(0.0, container.y2 - max_y2), 2),
        left=round(max(0.0, min_x - container.x), 2),
    )


def _is_horizontal_row(
    boxes: Sequence[BoundingBox],
    gap_tolerance: float = 4.0,
) -> bool:
    if len(boxes) < 2:
        return False
    ordered = sorted(boxes, key=lambda b: (b.x, b.y))
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        if b.x < a.x2 - gap_tolerance:
            return False
        # Require some vertical band overlap so items truly share a row
        y_overlap = min(a.y2, b.y2) - max(a.y, b.y)
        min_h = min(a.height, b.height)
        if min_h > 0 and y_overlap <= 0:
            return False
    return True


def _is_vertical_column(
    boxes: Sequence[BoundingBox],
    gap_tolerance: float = 4.0,
) -> bool:
    if len(boxes) < 2:
        return False
    ordered = sorted(boxes, key=lambda b: (b.y, b.x))
    for i in range(len(ordered) - 1):
        a, b = ordered[i], ordered[i + 1]
        if b.y < a.y2 - gap_tolerance:
            return False
    return True


def _infer_primary_alignment(
    container_span: float,
    start_pad: float,
    end_pad: float,
    gaps: Sequence[float],
    child_spans: Sequence[float],
) -> PrimaryAxisAlignItems:
    if len(child_spans) >= 2 and gaps:
        max_gap = max(gaps)
        min_gap = min(gaps)
        content_extent = container_span - start_pad - end_pad
        edge_to_edge = (
            container_span > 0
            and (content_extent / container_span) >= 0.72
            and start_pad <= 64.0
            and end_pad <= 64.0
        )
        if edge_to_edge and (
            (len(child_spans) == 2 and max_gap >= max(64.0, min(child_spans) * 0.5))
            or (
                len(child_spans) >= 3
                and max_gap >= 40.0
                and (max_gap - min_gap) <= max(16.0, max_gap * 0.25)
            )
        ):
            return "SPACE_BETWEEN"

    if abs(start_pad - end_pad) <= 12.0 and start_pad >= 12.0:
        return "CENTER"
    if start_pad > end_pad + 16.0 and end_pad <= 32.0:
        return "MAX"
    return "MIN"


def _infer_counter_alignment(
    container_start: float,
    container_end: float,
    child_starts: Sequence[float],
    child_ends: Sequence[float],
) -> CounterAxisAlignItems:
    if not child_starts:
        return "MIN"
    container_center = (container_start + container_end) / 2.0
    child_centers = [(s + e) / 2.0 for s, e in zip(child_starts, child_ends)]

    center_dev = sum(abs(c - container_center) for c in child_centers) / len(
        child_centers
    )
    start_dev = sum(abs(s - min(child_starts)) for s in child_starts) / len(
        child_starts
    )
    end_dev = sum(abs(e - max(child_ends)) for e in child_ends) / len(child_ends)

    # If children are well-centered within the container (e.g., navbar items)
    if center_dev <= 6.0:
        return "CENTER"
    if start_dev <= end_dev and start_dev <= center_dev:
        return "MIN"
    if end_dev < start_dev and end_dev <= center_dev:
        return "MAX"
    return "CENTER"


def infer_auto_layout(
    container_bounds: BoundingBox,
    children: Sequence[BoundingBox],
) -> AutoLayoutProps:
    """
    Deterministically infer Figma Auto Layout properties for a container frame
    given its bounds and its direct children's bounds.
    """
    if not children:
        return AutoLayoutProps(layout_mode="NONE")

    padding = _compute_padding(container_bounds, children)

    if len(children) == 1:
        child = children[0]
        mode = (
            "HORIZONTAL"
            if container_bounds.width >= container_bounds.height
            else "VERTICAL"
        )
        if mode == "HORIZONTAL":
            primary = _infer_primary_alignment(
                container_bounds.width,
                padding.left,
                padding.right,
                [],
                [child.width],
            )
            counter = _infer_counter_alignment(
                container_bounds.y,
                container_bounds.y2,
                [child.y],
                [child.y2],
            )
        else:
            primary = _infer_primary_alignment(
                container_bounds.height,
                padding.top,
                padding.bottom,
                [],
                [child.height],
            )
            counter = _infer_counter_alignment(
                container_bounds.x,
                container_bounds.x2,
                [child.x],
                [child.x2],
            )
        return AutoLayoutProps(
            layout_mode=mode,
            primary_axis_align_items=primary,
            counter_axis_align_items=counter,
            item_spacing=0.0,
            padding=padding,
        )

    if has_significant_overlap(children):
        return AutoLayoutProps(layout_mode="NONE", padding=padding)

    if _is_horizontal_row(children):
        ordered = sorted(children, key=lambda b: (b.x, b.y))
        gaps = [
            max(0.0, ordered[i + 1].x - ordered[i].x2)
            for i in range(len(ordered) - 1)
        ]
        primary = _infer_primary_alignment(
            container_bounds.width,
            padding.left,
            padding.right,
            gaps,
            [b.width for b in ordered],
        )
        counter = _infer_counter_alignment(
            container_bounds.y,
            container_bounds.y2,
            [b.y for b in ordered],
            [b.y2 for b in ordered],
        )
        spacing = 0.0 if primary == "SPACE_BETWEEN" else round(float(median(gaps)), 2)
        return AutoLayoutProps(
            layout_mode="HORIZONTAL",
            primary_axis_align_items=primary,
            counter_axis_align_items=counter,
            item_spacing=spacing,
            padding=padding,
        )

    if _is_vertical_column(children):
        ordered = sorted(children, key=lambda b: (b.y, b.x))
        gaps = [
            max(0.0, ordered[i + 1].y - ordered[i].y2)
            for i in range(len(ordered) - 1)
        ]
        primary = _infer_primary_alignment(
            container_bounds.height,
            padding.top,
            padding.bottom,
            gaps,
            [b.height for b in ordered],
        )
        counter = _infer_counter_alignment(
            container_bounds.x,
            container_bounds.x2,
            [b.x for b in ordered],
            [b.x2 for b in ordered],
        )
        spacing = 0.0 if primary == "SPACE_BETWEEN" else round(float(median(gaps)), 2)
        return AutoLayoutProps(
            layout_mode="VERTICAL",
            primary_axis_align_items=primary,
            counter_axis_align_items=counter,
            item_spacing=spacing,
            padding=padding,
        )

    return AutoLayoutProps(layout_mode="NONE", padding=padding)


def _is_horizontal_divider(node: SolvedNode) -> bool:
    return (
        node.kind == "FRAME"
        and node.bounds.height <= 3.0
        and node.bounds.width >= 60.0
    )


def _horizontal_band_layout(
    wrapper_bounds: BoundingBox,
    band_boxes: Sequence[BoundingBox],
) -> AutoLayoutProps:
    """Build a HORIZONTAL AutoLayoutProps for a verified left-to-right row band."""
    layout = infer_auto_layout(wrapper_bounds, band_boxes)
    if layout.layout_mode == "HORIZONTAL":
        return layout
    padding = _compute_padding(wrapper_bounds, band_boxes)
    gaps = [
        max(0.0, band_boxes[i + 1].x - band_boxes[i].x2)
        for i in range(len(band_boxes) - 1)
    ]
    primary = _infer_primary_alignment(
        wrapper_bounds.width,
        padding.left,
        padding.right,
        gaps,
        [b.width for b in band_boxes],
    )
    counter = _infer_counter_alignment(
        wrapper_bounds.y,
        wrapper_bounds.y2,
        [b.y for b in band_boxes],
        [b.y2 for b in band_boxes],
    )
    spacing = 0.0 if primary == "SPACE_BETWEEN" else round(float(median(gaps)), 2)
    return AutoLayoutProps(
        layout_mode="HORIZONTAL",
        primary_axis_align_items=primary,
        counter_axis_align_items=counter,
        item_spacing=spacing,
        padding=padding,
    )


def _group_mixed_rows(
    parent_id: str,
    children: list[SolvedNode],
) -> list[SolvedNode]:
    """
    When a container holds a mix of horizontally-aligned items and vertically-stacked
    items (e.g., a header row above a column of cards, or a multi-row, multi-column
    table card with avatars, text, pills, progress bars, and divider lines),
    synthesize intermediate HORIZONTAL Auto Layout wrapper frames around multi-item
    horizontal bands so the parent stacks cleanly as a VERTICAL Auto Layout frame.
    """
    if len(children) < 3:
        return children
    boxes = [c.bounds for c in children]
    if (
        has_significant_overlap(boxes)
        or _is_horizontal_row(boxes)
        or _is_vertical_column(boxes)
    ):
        return children

    ordered = sorted(children, key=lambda c: (c.bounds.y, c.bounds.x))
    bands: list[list[SolvedNode]] = []

    for node in ordered:
        # Keep horizontal divider lines in their own standalone vertical band
        if _is_horizontal_divider(node):
            bands.append([node])
            continue

        placed = False
        for band in bands:
            if len(band) == 1 and _is_horizontal_divider(band[0]):
                continue
            # Ensure horizontal non-overlap with existing items in the band so
            # distinct stacked rows never merge into the same horizontal band.
            if any(
                node.bounds.x < item.bounds.x2 - 4.0
                and item.bounds.x < node.bounds.x2 - 4.0
                for item in band
            ):
                continue

            band_y1 = min(item.bounds.y for item in band)
            band_y2 = max(item.bounds.y2 for item in band)
            band_h = band_y2 - band_y1
            band_cy = (band_y1 + band_y2) / 2.0
            overlap = min(band_y2, node.bounds.y2) - max(band_y1, node.bounds.y)
            min_h = min(band_h, node.bounds.height)

            same_vertical_band = (
                (min_h > 0 and overlap >= min_h * 0.3)
                or (band_y1 - 2.0 <= node.bounds.cy <= band_y2 + 2.0)
                or (abs(node.bounds.cy - band_cy) <= max(8.0, band_h * 0.45))
            )
            if same_vertical_band:
                band.append(node)
                placed = True
                break
        if not placed:
            bands.append([node])

    if len(bands) < 2 or not any(len(band) >= 2 for band in bands):
        return children

    # Order bands top-to-bottom so divider lines stay interleaved between rows
    bands.sort(key=lambda b: (min(n.bounds.y for n in b), min(n.bounds.x for n in b)))

    grouped: list[SolvedNode] = []
    for idx, band in enumerate(bands):
        if len(band) == 1:
            grouped.append(band[0])
            continue
        band_sorted = sorted(band, key=lambda n: (n.bounds.x, n.bounds.y))
        band_boxes = [n.bounds for n in band_sorted]
        if any(
            band_boxes[i + 1].x < band_boxes[i].x2 - 4.0
            for i in range(len(band_boxes) - 1)
        ):
            return children

        min_x = min(b.x for b in band_boxes)
        min_y = min(b.y for b in band_boxes)
        max_x2 = max(b.x2 for b in band_boxes)
        max_y2 = max(b.y2 for b in band_boxes)
        wrapper_bounds = BoundingBox(
            x=min_x,
            y=min_y,
            width=max(0.0, max_x2 - min_x),
            height=max(0.0, max_y2 - min_y),
        )
        wrapper_layout = _horizontal_band_layout(wrapper_bounds, band_boxes)
        grouped.append(
            SolvedNode(
                id=f"{parent_id}-row-{idx}",
                kind="FRAME",
                bounds=wrapper_bounds,
                auto_layout=wrapper_layout,
                children=band_sorted,
                synthetic=True,
            )
        )

    return grouped


_Z_ORDER_RANK: dict[str, int] = {
    "FRAME": 0,
    "IMAGE": 1,
    "VECTOR": 2,
    "TEXT": 3,
}


def _z_order_key(node: SolvedNode) -> tuple[int, float, float, float, str]:
    rank = _Z_ORDER_RANK.get(node.kind, 2)
    area_key = -node.bounds.area if node.kind in ("FRAME", "IMAGE") else 0.0
    return (rank, area_key, node.bounds.y, node.bounds.x, node.id)


def _element_to_ir_kind(el: DetectedElement) -> str:
    if el.kind == "TEXT":
        return "TEXT"
    if el.kind == "IMAGE":
        return "IMAGE"
    if el.kind in ("ICON", "CHART"):
        return "VECTOR"
    return "FRAME"


def solve_layout_tree(extraction: Any) -> SolvedNode:
    """
    Build a recursive SolvedNode tree from a VisionExtractionResult and infer
    Figma Auto Layout properties bottom-up for every frame.
    """
    ext: VisionExtractionResult = normalize_extraction(extraction)
    by_id = {el.id: el for el in ext.elements}

    def build_node(el_id: str) -> SolvedNode:
        el = by_id[el_id]
        ir_kind = _element_to_ir_kind(el)

        if ir_kind != "FRAME":
            return SolvedNode(
                id=el.id,
                kind=ir_kind,  # type: ignore[arg-type]
                bounds=el.bounds,
                element=el,
            )

        child_nodes = [build_node(cid) for cid in el.children_ids if cid in by_id]
        child_nodes = _group_mixed_rows(el.id, child_nodes)
        layout = infer_auto_layout(el.bounds, [c.bounds for c in child_nodes])

        if layout.layout_mode == "HORIZONTAL":
            child_nodes.sort(key=lambda c: (c.bounds.x, c.bounds.y))
        elif layout.layout_mode == "VERTICAL":
            child_nodes.sort(key=lambda c: (c.bounds.y, c.bounds.x))
        else:
            child_nodes.sort(key=_z_order_key)

        return SolvedNode(
            id=el.id,
            kind="FRAME",
            bounds=el.bounds,
            element=el,
            auto_layout=layout,
            children=child_nodes,
        )

    root_ids = ext.root_element_ids or [
        el.id for el in ext.elements if el.parent_id is None
    ]
    root_children = [build_node(rid) for rid in root_ids if rid in by_id]
    root_bounds = BoundingBox(
        x=0.0,
        y=0.0,
        width=float(ext.image_width),
        height=float(ext.image_height),
    )
    root_children = _group_mixed_rows("root", root_children)
    root_layout = infer_auto_layout(
        root_bounds, [c.bounds for c in root_children]
    )

    if root_layout.layout_mode == "HORIZONTAL":
        root_children.sort(key=lambda c: (c.bounds.x, c.bounds.y))
    elif root_layout.layout_mode == "VERTICAL":
        root_children.sort(key=lambda c: (c.bounds.y, c.bounds.x))
    else:
        root_children.sort(key=_z_order_key)

    return SolvedNode(
        id="root",
        kind="FRAME",
        bounds=root_bounds,
        auto_layout=root_layout,
        children=root_children,
        synthetic=True,
    )
