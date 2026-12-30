from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from vision_pipeline.models import BoundingBox, DetectedElement


def intersection_area(a: BoundingBox, b: BoundingBox) -> float:
    ix1 = max(a.x, b.x)
    iy1 = max(a.y, b.y)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def compute_iou(a: BoundingBox, b: BoundingBox) -> float:
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def containment_ratio(inner: BoundingBox, outer: BoundingBox) -> float:
    """Fraction of `inner`'s area that lies inside `outer`."""
    if inner.area <= 0.0:
        return 0.0
    return intersection_area(inner, outer) / inner.area


def class_aware_nms(
    elements: Sequence[DetectedElement],
    iou_threshold: float = 0.5,
) -> list[DetectedElement]:
    """Deterministic class-aware Non-Maximum Suppression."""
    grouped: dict[str, list[DetectedElement]] = defaultdict(list)
    for element in elements:
        grouped[element.kind].append(element)

    kept: list[DetectedElement] = []
    for kind in sorted(grouped.keys()):
        candidates = sorted(
            grouped[kind],
            key=lambda el: (
                -el.confidence,
                -el.bounds.area,
                el.bounds.y,
                el.bounds.x,
                el.id,
            ),
        )
        selected: list[DetectedElement] = []
        for candidate in candidates:
            suppressed = False
            for existing in selected:
                iou = compute_iou(candidate.bounds, existing.bounds)
                # Suppress nested/redundant inner CHART contours inside a wider CHART
                if kind == "CHART" and containment_ratio(candidate.bounds, existing.bounds) >= 0.70:
                    suppressed = True
                    break
                if iou >= iou_threshold:
                    # Preserve progress bar accent fills nested inside wider tracks
                    if candidate.bounds.height <= 16.0 and existing.bounds.height <= 16.0:
                        cand_in_exist = (
                            containment_ratio(candidate.bounds, existing.bounds) >= 0.85
                            and candidate.bounds.width <= existing.bounds.width * 0.92
                        )
                        exist_in_cand = (
                            containment_ratio(existing.bounds, candidate.bounds) >= 0.85
                            and existing.bounds.width <= candidate.bounds.width * 0.92
                        )
                        if cand_in_exist or exist_in_cand:
                            continue
                    suppressed = True
                    break
            if not suppressed:
                selected.append(candidate)
        kept.extend(selected)

    # Cross-class cleanup for inner/outer Canny contour duplicates:
    # - Drop BUTTON duplicates nested tightly inside an INPUT (e.g. 2-3px inset)
    # - Drop CHART duplicates that coincide with an IMAGE (e.g. circular avatar)
    # - Drop ICON duplicates that are just the inner border contour of a CONTAINER
    #   (e.g. 149x149 ring contour inside a 157x157 circular icon button)
    # - Drop phantom ICON/CONTAINER/BUTTON contours inside small cropped IMAGEs
    #   (e.g. facial features detected inside portrait avatars or logo badges)
    inputs = [el for el in kept if el.kind == "INPUT"]
    images = [el for el in kept if el.kind == "IMAGE"]
    small_images = [
        img for img in images if img.bounds.width <= 300.0 and img.bounds.height <= 300.0
    ]
    containers = [el for el in kept if el.kind == "CONTAINER"]
    buttons = [el for el in kept if el.kind == "BUTTON"]
    box_shells = [*inputs, *buttons, *containers]
    final_kept: list[DetectedElement] = []
    for el in kept:
        if el.kind == "BUTTON" and any(
            compute_iou(el.bounds, inp.bounds) >= 0.78 for inp in inputs
        ):
            continue
        # Collapse concentric inner/outer Canny border duplicates across BUTTON & CONTAINER
        # (e.g. 78x30 inner contour inside 82x33 bordered '8:00 PM' button), keeping the
        # true outer shell while preserving thin progress-bar fills (height <= 16).
        if (
            el.kind in ("CONTAINER", "BUTTON")
            and el.bounds.height > 16.0
            and any(
                shell is not el
                and shell.bounds.area > el.bounds.area
                and el.bounds.area >= shell.bounds.area * 0.68
                and el.bounds.x >= shell.bounds.x - 1.0
                and el.bounds.y >= shell.bounds.y - 1.0
                and el.bounds.x2 <= shell.bounds.x2 + 1.0
                and el.bounds.y2 <= shell.bounds.y2 + 1.0
                and (el.bounds.x - shell.bounds.x) <= 5.0
                and (shell.bounds.x2 - el.bounds.x2) <= 5.0
                and (el.bounds.y - shell.bounds.y) <= 5.0
                and (shell.bounds.y2 - el.bounds.y2) <= 5.0
                for shell in box_shells
            )
        ):
            continue
        if el.kind == "CHART" and any(
            compute_iou(el.bounds, img.bounds) >= 0.70
            or containment_ratio(el.bounds, img.bounds) >= 0.80
            for img in images
        ):
            continue
        if el.kind == "ICON" and any(
            compute_iou(el.bounds, cont.bounds) >= 0.78 for cont in containers
        ):
            continue
        if el.kind in ("ICON", "CONTAINER", "BUTTON") and any(
            containment_ratio(el.bounds, img.bounds) >= 0.75
            and el.bounds.area < img.bounds.area
            for img in small_images
        ):
            continue
        final_kept.append(el)

    final_kept.sort(key=lambda el: (el.bounds.y, el.bounds.x, -el.bounds.area, el.id))
    return final_kept


_LEAF_KINDS = frozenset({"TEXT", "ICON", "IMAGE", "CHART"})
_ENCLOSING_PARENT_KINDS = frozenset({"CONTAINER", "BUTTON", "INPUT"})
_RELAXED_CHILD_KINDS = frozenset({"TEXT", "ICON"})


def _center_strictly_inside(inner: BoundingBox, outer: BoundingBox) -> bool:
    cx = inner.x + inner.width / 2.0
    cy = inner.y + inner.height / 2.0
    return outer.x < cx < outer.x2 and outer.y < cy < outer.y2


def build_containment_tree(
    elements: Sequence[DetectedElement],
    containment_threshold: float = 0.85,
) -> tuple[list[DetectedElement], list[str]]:
    """
    Assign each element to its tightest enclosing parent element based on spatial
    containment. Returns (updated_elements, root_element_ids).
    """
    cloned = [
        el.model_copy(update={"parent_id": None, "children_ids": []})
        for el in elements
    ]
    by_id = {el.id: el for el in cloned}

    for child in cloned:
        best_parent: DetectedElement | None = None
        for candidate in cloned:
            if candidate.id == child.id:
                continue
            # Leaf nodes (TEXT, ICON, IMAGE) must never become parents
            if candidate.kind in _LEAF_KINDS:
                continue
            # Parent must be strictly larger than child
            if candidate.bounds.area <= child.bounds.area * 1.05:
                continue

            ratio = containment_ratio(child.bounds, candidate.bounds)
            if (
                child.kind in _RELAXED_CHILD_KINDS
                and candidate.kind in _ENCLOSING_PARENT_KINDS
            ):
                relaxed_threshold = min(containment_threshold, 0.70)
                if ratio < relaxed_threshold and not _center_strictly_inside(
                    child.bounds, candidate.bounds
                ):
                    continue
            elif ratio < containment_threshold:
                continue

            if best_parent is None:
                best_parent = candidate
            elif candidate.bounds.area < best_parent.bounds.area:
                best_parent = candidate
            elif (
                candidate.bounds.area == best_parent.bounds.area
                and candidate.kind == "CONTAINER"
                and best_parent.kind != "CONTAINER"
            ):
                best_parent = candidate

        if best_parent is not None:
            child.parent_id = best_parent.id
            by_id[best_parent.id].children_ids.append(child.id)

    # Sort children top-to-bottom, left-to-right for deterministic layout ordering
    for el in cloned:
        el.children_ids.sort(
            key=lambda cid: (by_id[cid].bounds.y, by_id[cid].bounds.x, cid)
        )

    root_ids = [el.id for el in cloned if el.parent_id is None]
    root_ids.sort(key=lambda rid: (by_id[rid].bounds.y, by_id[rid].bounds.x, rid))
    return cloned, root_ids
