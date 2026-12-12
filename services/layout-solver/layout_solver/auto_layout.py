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

    if abs(start_pad - end_pad) <= 4.0 and start_pad >= 12.0:
        if len(child_spans) == 1 and container_span > 0 and (child_spans[0] / container_span) >= 0.72:
            if abs(start_pad - end_pad) <= 2.5:
                return "CENTER"
            return "MIN" if start_pad <= end_pad else "MAX"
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

    # For a single child, require genuine left/right (or top/bottom) margin
    # symmetry within <= 4px before centering so wide left-aligned text inside
    # cards (e.g. IF/THEN automation rules) is never shifted to CENTER.
    if len(child_starts) == 1:
        start_pad = child_starts[0] - container_start
        end_pad = container_end - child_ends[0]
        if abs(start_pad - end_pad) <= 4.0:
            return "CENTER"
        return "MIN" if start_pad <= end_pad else "MAX"

    container_center = (container_start + container_end) / 2.0
    child_centers = [(s + e) / 2.0 for s, e in zip(child_starts, child_ends)]

    center_dev = sum(abs(c - container_center) for c in child_centers) / len(
        child_centers
    )
    start_dev = sum(abs(s - min(child_starts)) for s in child_starts) / len(
        child_starts
    )
    end_dev = sum(abs(e - max(child_ends)) for e in child_ends) / len(child_ends)
    left_margin = min(child_starts) - container_start
    right_margin = container_end - max(child_ends)

    # Prefer MIN when children share a clean start edge and are clearly left/top-anchored
    if start_dev <= 3.5 and (center_dev > 3.5 or left_margin + 6.0 < right_margin):
        return "MIN"
    # If children are well-centered within the container (e.g., navbar items)
    if center_dev <= 6.0:
        return "CENTER"
    if start_dev <= end_dev and start_dev <= center_dev:
        return "MIN"
    if end_dev < start_dev and end_dev <= center_dev:
        return "MAX"
    return "CENTER"


def _simulate_auto_layout_drift(
    container: BoundingBox,
    ordered: Sequence[BoundingBox],
    mode: str,
    primary: PrimaryAxisAlignItems,
    counter: CounterAxisAlignItems,
    spacing: float,
    padding: PaddingBox,
) -> tuple[float, float]:
    """
    Simulate Figma's Auto Layout child placement and return
    `(max_primary_drift, max_counter_drift)` in pixels against the true
    detected child coordinates.
    """
    n = len(ordered)
    if n == 0 or mode not in ("HORIZONTAL", "VERTICAL"):
        return (0.0, 0.0)

    if mode == "HORIZONTAL":
        inner_p = max(0.0, container.width - padding.left - padding.right)
        inner_c = max(0.0, container.height - padding.top - padding.bottom)
        p_origin = container.x + padding.left
        c_origin = container.y + padding.top
        p_sizes = [b.width for b in ordered]
        c_sizes = [b.height for b in ordered]
        p_actual = [b.x for b in ordered]
        c_actual = [b.y for b in ordered]
    else:
        inner_p = max(0.0, container.height - padding.top - padding.bottom)
        inner_c = max(0.0, container.width - padding.left - padding.right)
        p_origin = container.y + padding.top
        c_origin = container.x + padding.left
        p_sizes = [b.height for b in ordered]
        c_sizes = [b.width for b in ordered]
        p_actual = [b.y for b in ordered]
        c_actual = [b.x for b in ordered]

    total_p = sum(p_sizes)
    if primary == "SPACE_BETWEEN" and n >= 2:
        step_gap = max(0.0, (inner_p - total_p) / float(n - 1))
        cursor = p_origin
    else:
        step_gap = spacing
        content_p = total_p + spacing * max(0, n - 1)
        if primary == "CENTER":
            cursor = p_origin + (inner_p - content_p) / 2.0
        elif primary == "MAX":
            cursor = p_origin + (inner_p - content_p)
        else:
            cursor = p_origin

    max_p_drift = 0.0
    max_c_drift = 0.0
    for idx in range(n):
        sim_p = cursor
        cursor += p_sizes[idx] + step_gap

        if counter == "CENTER":
            sim_c = c_origin + (inner_c - c_sizes[idx]) / 2.0
        elif counter == "MAX":
            sim_c = c_origin + (inner_c - c_sizes[idx])
        else:
            sim_c = c_origin

        max_p_drift = max(max_p_drift, abs(sim_p - p_actual[idx]))
        max_c_drift = max(max_c_drift, abs(sim_c - c_actual[idx]))

    return (max_p_drift, max_c_drift)


def _best_counter_alignment_for_drift(
    container: BoundingBox,
    ordered: Sequence[BoundingBox],
    mode: str,
    primary: PrimaryAxisAlignItems,
    default_counter: CounterAxisAlignItems,
    spacing: float,
    padding: PaddingBox,
) -> tuple[CounterAxisAlignItems, float, float]:
    """
    Pick whichever counter-axis alignment minimizes pixel drift against the
    original screenshot, keeping `default_counter` on ties.
    """
    best_c = default_counter
    best_p_drift, best_c_drift = _simulate_auto_layout_drift(
        container, ordered, mode, primary, default_counter, spacing, padding
    )
    for cand in ("MIN", "CENTER", "MAX"):
        if cand == default_counter:
            continue
        p_d, c_d = _simulate_auto_layout_drift(
            container, ordered, mode, primary, cand, spacing, padding  # type: ignore[arg-type]
        )
        if c_d + 0.5 < best_c_drift:
            best_c = cand  # type: ignore[assignment]
            best_p_drift, best_c_drift = p_d, c_d
    return (best_c, best_p_drift, best_c_drift)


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

    # If any child extends substantially outside the container (e.g. Order Book
    # text overhanging a partial depth-bar fill), keep layout_mode="NONE" so
    # Auto Layout does not shove or clip the overhanging text inside the bar.
    if any(
        c.x < container_bounds.x - 6.0
        or c.x2 > container_bounds.x2 + 6.0
        or c.y < container_bounds.y - 6.0
        or c.y2 > container_bounds.y2 + 6.0
        for c in children
    ):
        return AutoLayoutProps(layout_mode="NONE", padding=padding)

    if len(children) == 1:
        child = children[0]
        mode = (
            "HORIZONTAL"
            if container_bounds.width >= container_bounds.height
            else "VERTICAL"
        )
        if mode == "HORIZONTAL":
            # Compact CTA buttons & pill chips (e.g. 'IF', 'Review Swap' at 3.5x retina)
            # with a single short label roughly centered should snap to CENTER even
            # if OCR tight-box right-padding differs slightly from left-padding.
            is_centered_pill = (
                container_bounds.height <= 200.0
                and padding.left >= 10.0
                and padding.right >= 10.0
                and child.width <= container_bounds.width * 0.72
                and abs(padding.left - padding.right)
                <= max(24.0, container_bounds.width * 0.12)
            )
            primary = (
                "CENTER"
                if is_centered_pill
                else _infer_primary_alignment(
                    container_bounds.width,
                    padding.left,
                    padding.right,
                    [],
                    [child.width],
                )
            )
            counter = (
                "CENTER"
                if is_centered_pill
                else _infer_counter_alignment(
                    container_bounds.y,
                    container_bounds.y2,
                    [child.y],
                    [child.y2],
                )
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
        # Multi-column table rows/headers (5+ items) OR 3-4 item holding/list
        # rows with extreme gap skew (e.g. [Logo, Title, Sparkline, Price] with
        # 22px vs 320px gap) lose alignment if forced into one median itemSpacing.
        if (
            primary != "SPACE_BETWEEN"
            and gaps
            and (
                (
                    len(ordered) >= 5
                    and (max(gaps) - min(gaps)) > 40.0
                    and max(gaps) >= max(40.0, min(gaps) * 1.6)
                )
                or (
                    len(ordered) >= 3
                    and (max(gaps) - min(gaps)) > max(120.0, container_bounds.width * 0.14)
                    and max(gaps) >= max(80.0, min(gaps) * 3.0)
                )
            )
        ):
            return AutoLayoutProps(layout_mode="NONE", padding=padding)
        counter = _infer_counter_alignment(
            container_bounds.y,
            container_bounds.y2,
            [b.y for b in ordered],
            [b.y2 for b in ordered],
        )
        spacing = 0.0 if primary == "SPACE_BETWEEN" else round(float(median(gaps)), 2)
        counter, p_drift, c_drift = _best_counter_alignment_for_drift(
            container_bounds, ordered, "HORIZONTAL", primary, counter, spacing, padding
        )
        if p_drift > max(16.0, container_bounds.width * 0.05) or c_drift > 16.0:
            return AutoLayoutProps(layout_mode="NONE", padding=padding)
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
        counter, p_drift, c_drift = _best_counter_alignment_for_drift(
            container_bounds, ordered, "VERTICAL", primary, counter, spacing, padding
        )
        if p_drift > max(16.0, container_bounds.height * 0.05) or c_drift > 16.0:
            return AutoLayoutProps(layout_mode="NONE", padding=padding)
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


def _is_vertical_divider(node: SolvedNode) -> bool:
    return (
        node.kind == "FRAME"
        and node.bounds.width <= 3.0
        and node.bounds.height >= 60.0
    )


def _horizontal_band_layout(
    wrapper_bounds: BoundingBox,
    band_boxes: Sequence[BoundingBox],
) -> AutoLayoutProps:
    """Build a HORIZONTAL AutoLayoutProps for a verified left-to-right row band."""
    layout = infer_auto_layout(wrapper_bounds, band_boxes)
    if layout.layout_mode == "HORIZONTAL":
        return layout
    # Respect layout_mode == "NONE" when infer_auto_layout intentionally fell
    # back due to unequal multi-column table gaps (5+ items).
    ordered = sorted(band_boxes, key=lambda b: (b.x, b.y))
    gaps = [
        max(0.0, ordered[i + 1].x - ordered[i].x2)
        for i in range(len(ordered) - 1)
    ]
    if (
        gaps
        and (
            (
                len(ordered) >= 5
                and (max(gaps) - min(gaps)) > 40.0
                and max(gaps) >= max(40.0, min(gaps) * 1.6)
            )
            or (
                len(ordered) >= 3
                and (max(gaps) - min(gaps)) > max(120.0, wrapper_bounds.width * 0.14)
                and max(gaps) >= max(80.0, min(gaps) * 3.0)
            )
        )
    ):
        return AutoLayoutProps(layout_mode="NONE", padding=layout.padding)
    padding = _compute_padding(wrapper_bounds, ordered)
    primary = _infer_primary_alignment(
        wrapper_bounds.width,
        padding.left,
        padding.right,
        gaps,
        [b.width for b in ordered],
    )
    counter = _infer_counter_alignment(
        wrapper_bounds.y,
        wrapper_bounds.y2,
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
        # Keep horizontal and vertical divider lines standalone so a tall
        # sidebar divider never fuses sidebar nav items with main-content cards.
        if _is_horizontal_divider(node) or _is_vertical_divider(node):
            bands.append([node])
            continue

        placed = False
        for band in bands:
            if len(band) == 1 and (
                _is_horizontal_divider(band[0]) or _is_vertical_divider(band[0])
            ):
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
            max_h = max(band_h, node.bounds.height)

            # Avoid merging tiny sidebar items (15px text/icons) with huge
            # multi-hundred-pixel cards (e.g. 334px chart card or 262px table)
            # into a single horizontal band.
            if max_h > 64.0 and min_h > 0 and (max_h / min_h) > 3.5:
                continue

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

    # If sibling single-frame rows inside this container share a common left
    # edge (e.g. table rows 1-3 at x=273 while row 4 has no outer box and starts
    # at x=290), align synthetic row wrappers to that common left edge so a
    # parent VERTICAL Auto Layout does not shift the synthetic row leftward.
    sibling_frame_xs = [
        band[0].bounds.x
        for band in bands
        if len(band) == 1
        and band[0].kind == "FRAME"
        and not _is_horizontal_divider(band[0])
        and not _is_vertical_divider(band[0])
    ]
    ref_left_x = min(sibling_frame_xs) if sibling_frame_xs else None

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
        wrapper_x = (
            ref_left_x
            if ref_left_x is not None and 4.0 < (min_x - ref_left_x) <= 40.0
            else min_x
        )
        wrapper_bounds = BoundingBox(
            x=wrapper_x,
            y=min_y,
            width=max(0.0, max_x2 - wrapper_x),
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
    # Enforce clean z-order layering:
    # 0 = Large structural cards & sheets (largest first -> painted in back)
    # 1 = Images
    # 2 = Vectors (charts, icons)
    # 3 = Text
    # 4 = Floating overlay controls (step connectors conn-*, floating circular
    #     action buttons like Swap ↑↓, and compact elevated chart tooltips)
    if node.id.startswith("conn-"):
        return (4, 0.0, node.bounds.y, node.bounds.x, node.id)
    if (
        node.kind == "FRAME"
        and node.element is not None
        and node.element.corner_radius is not None
        and node.element.corner_radius >= min(node.bounds.width, node.bounds.height) * 0.45
        and 0.85 <= (node.bounds.width / max(node.bounds.height, 1.0)) <= 1.18
        and 48.0 <= node.bounds.width <= 180.0
    ):
        return (4, -node.bounds.area, node.bounds.y, node.bounds.x, node.id)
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


def _snap_sibling_card_dimensions(children: list[SolvedNode]) -> None:
    """
    When 2+ sibling FRAME cards in a horizontal or vertical grid have nearly
    identical dimensions (within ±3px due to Canny contour jitter, e.g. four KPI
    cards at 141/139/141/140px), snap their width/height to the exact median so
    matching cards have uniform, pixel-crisp sizes in Figma.
    """
    cards = [
        c
        for c in children
        if c.kind == "FRAME"
        and not c.synthetic
        and c.bounds.width >= 60.0
        and c.bounds.height >= 40.0
    ]
    if len(cards) < 2:
        return

    widths = [c.bounds.width for c in cards]
    heights = [c.bounds.height for c in cards]
    if (max(heights) - min(heights)) <= 4.0:
        snapped_h = round(float(median(heights)), 2)
        for c in cards:
            c.bounds = c.bounds.model_copy(update={"height": snapped_h})
    if (max(widths) - min(widths)) <= 4.0:
        snapped_w = round(float(median(widths)), 2)
        for c in cards:
            c.bounds = c.bounds.model_copy(update={"width": snapped_w})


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
        _snap_sibling_card_dimensions(child_nodes)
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
