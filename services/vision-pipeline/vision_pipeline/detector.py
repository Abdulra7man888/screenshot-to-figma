from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional

import numpy as np
from PIL import Image

from vision_pipeline.models import BoundingBox, DetectedElement, ElementKind


class ElementDetector(ABC):
    @abstractmethod
    def detect(self, image: Image.Image) -> list[DetectedElement]:
        """Detect UI elements in the given PIL RGB image."""


def _is_high_variance_visual(patch: np.ndarray) -> bool:
    """
    Detect real photos and avatars by checking interior color variance, edge
    density, and multi-color richness (distinct quantized RGB buckets), so
    flat/2-color UI cards and line charts are excluded.
    """
    h, w, _ = patch.shape
    if h < 48 or w < 48:
        return False
    inner = patch[4:-4, 4:-4, :].astype(np.float32)
    if inner.size == 0:
        return False
    color_std = float(np.mean(np.std(inner.reshape(-1, 3), axis=0)))
    dx = np.max(np.abs(np.diff(inner, axis=1)), axis=2)
    dy = np.max(np.abs(np.diff(inner, axis=0)), axis=2)
    edge_density = float(np.mean(dx > 20.0) + np.mean(dy > 20.0)) / 2.0
    if not (color_std >= 38.0 and edge_density >= 0.08):
        return False

    # Require rich color diversity typical of real photos/avatars rather than
    # 2-3 color UI cards or flat illustrations.
    quantized = (inner.reshape(-1, 3) // 16).astype(np.int32)
    packed = quantized[:, 0] * 256 + quantized[:, 1] * 16 + quantized[:, 2]
    unique_buckets = int(np.unique(packed).size)
    return unique_buckets >= 24


def _is_circular_avatar(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> bool:
    """
    Detect circular avatars: square-ish IMAGE boxes whose 4 corners all match
    the surrounding exterior background while differing from the interior center.
    """
    if w < 24 or h < 24:
        return False
    aspect = w / max(float(h), 1.0)
    if not (0.8 <= aspect <= 1.25):
        return False

    img_h, img_w = arr.shape[:2]
    corners = np.array(
        [
            arr[y, x],
            arr[y, min(img_w - 1, x + w - 1)],
            arr[min(img_h - 1, y + h - 1), x],
            arr[min(img_h - 1, y + h - 1), min(img_w - 1, x + w - 1)],
        ],
        dtype=np.float32,
    )
    corner_med = np.median(corners, axis=0)
    if float(np.max(np.linalg.norm(corners - corner_med, axis=1))) > 18.0:
        return False

    # If exterior pixels exist just outside the box, verify corners match exterior
    ext_samples: list[np.ndarray] = []
    if x > 0:
        ext_samples.append(arr[y, x - 1].astype(np.float32))
    if y > 0:
        ext_samples.append(arr[y - 1, x].astype(np.float32))
    if x + w < img_w:
        ext_samples.append(arr[y, x + w].astype(np.float32))
    if y + h < img_h:
        ext_samples.append(arr[y + h, x].astype(np.float32))
    if ext_samples:
        ext_med = np.median(np.stack(ext_samples, axis=0), axis=0)
        if float(np.linalg.norm(corner_med - ext_med)) > 20.0:
            return False

    center_px = arr[y + h // 2, x + w // 2].astype(np.float32)
    return float(np.linalg.norm(center_px - corner_med)) >= 20.0


def _is_chart_region(patch: np.ndarray) -> bool:
    """
    Detect dark-mode or light-mode line/area charts and sparklines whose
    interior is mostly uniform background with a foreground/accent curve
    spanning horizontally with non-trivial vertical variation.
    """
    h, w, _ = patch.shape
    if w < 100 or h < 56:
        return False
    inner = patch[6:-6, 6:-6, :].astype(np.float32)
    inner_h, inner_w, _ = inner.shape
    if inner_h < 20 or inner_w < 40:
        return False

    # Background baseline via per-channel median of the interior
    bg_median = np.median(inner.reshape(-1, 3), axis=0)
    dist = np.max(np.abs(inner - bg_median), axis=2)
    chroma = np.max(inner, axis=2) - np.min(inner, axis=2)

    # Require pixels to depart from the background median so tinted solid dark
    # cards (e.g. #0F172A with chroma ~27) do not self-trigger as foreground.
    active = (dist >= 22.0) | ((dist >= 10.0) & (chroma >= 24.0))
    ratio = float(np.mean(active))
    if not (0.015 <= ratio <= 0.55):
        return False

    # Horizontal span: active foreground pixels appear across >= 35% of columns
    col_coverage = float(np.mean(np.any(active, axis=0)))
    if col_coverage < 0.35:
        return False

    # Vertical variation: std of active pixel y-coordinates >= height * 0.08
    ys, _ = np.nonzero(active)
    if ys.size < 16:
        return False
    y_std = float(np.std(ys.astype(np.float32)))
    if y_std < float(h) * 0.08:
        return False

    return True


def _estimate_corner_radius(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> float:
    """
    Estimate approximate corner radius by inspecting how far along the top-left
    diagonal pixels match the exterior corner pixel instead of the interior fill.
    """
    if w < 16 or h < 16:
        return 0.0
    max_r = min(24, w // 4, h // 4)
    corner_px = arr[y, x].astype(np.float32)
    inner_px = arr[y + max_r, x + max_r].astype(np.float32)
    if float(np.linalg.norm(corner_px - inner_px)) < 12.0:
        return 0.0

    # Walk diagonal from (x, y) inward until pixel departs from exterior corner color
    diag_steps = 0
    for d in range(1, max_r):
        px = arr[y + d, x + d].astype(np.float32)
        if float(np.linalg.norm(px - corner_px)) < 12.0:
            diag_steps += 1
        else:
            break

    if diag_steps <= 0:
        return 0.0
    # For a circle of radius r, diagonal distance from corner to arc is r * (1 - 1/sqrt(2)) ≈ 0.293 * r
    estimated = diag_steps / 0.293
    return float(min(max_r, round(estimated / 2.0) * 2.0))


def _classify_box(
    width: float,
    height: float,
    canvas_area: float,
    patch: np.ndarray,
) -> ElementKind:
    area = width * height
    aspect = width / max(height, 1.0)

    if width <= 48 and height <= 48 and 0.6 <= aspect <= 1.65:
        return "ICON"
    if (
        area < canvas_area * 0.6
        and width >= 100
        and height >= 56
        and _is_chart_region(patch)
    ):
        return "CHART"
    if 24 <= height <= 64 and aspect >= 1.8 and area < canvas_area * 0.25:
        return "BUTTON"
    if _is_high_variance_visual(patch) and area < canvas_area * 0.6:
        return "IMAGE"
    return "CONTAINER"


def _is_bordered_input(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> bool:
    """
    Detect bordered input fields / search bars (28 <= h <= 56, aspect >= 2.5)
    with a distinct 1-2px perimeter border and an interior fill close to the
    surrounding surface (distinguishing inputs from solid high-contrast CTA buttons).
    """
    img_h, img_w = arr.shape[:2]
    if not (28 <= h <= 56):
        return False
    if w / max(float(h), 1.0) < 2.5:
        return False
    if w > int(img_w * 0.78):
        return False
    if w < 10 or h < 10:
        return False

    patch = arr[y : y + h, x : x + w].astype(np.float32)
    inner = patch[3:-3, 3:-3]
    if inner.size == 0:
        return False

    inner_flat = inner.reshape(-1, 3)
    inner_med = np.median(inner_flat, axis=0)
    # Interior must be mostly uniform fill (allowing placeholder text/icon)
    inner_uniform = float(
        np.mean(np.linalg.norm(inner_flat - inner_med, axis=1) <= 22.0)
    )
    if inner_uniform < 0.60:
        return False

    # Outer 2px border must contrast against the interior fill
    b = 2
    border = np.concatenate(
        [
            patch[:b, :, :].reshape(-1, 3),
            patch[-b:, :, :].reshape(-1, 3),
            patch[:, :b, :].reshape(-1, 3),
            patch[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    border_distinct = float(
        np.mean(np.linalg.norm(border - inner_med, axis=1) >= 12.0)
    )
    if border_distinct < 0.45:
        return False

    # Interior fill should be close to the surrounding card/canvas background
    # (unlike a bold solid CTA button)
    ext_parts: list[np.ndarray] = []
    if y >= 2:
        ext_parts.append(arr[y - 2 : y, x : x + w].reshape(-1, 3))
    if y + h + 2 <= img_h:
        ext_parts.append(arr[y + h : y + h + 2, x : x + w].reshape(-1, 3))
    if x >= 2:
        ext_parts.append(arr[y : y + h, x - 2 : x].reshape(-1, 3))
    if x + w + 2 <= img_w:
        ext_parts.append(arr[y : y + h, x + w : x + w + 2].reshape(-1, 3))
    non_empty = [p for p in ext_parts if p.size > 0]
    if non_empty:
        ext_med = np.median(
            np.concatenate(non_empty, axis=0).astype(np.float32), axis=0
        )
        if float(np.linalg.norm(inner_med - ext_med)) > 48.0:
            return False

    return True


def _extract_divider_lines(arr: np.ndarray) -> list[DetectedElement]:
    """
    Detect thin 1px-3px horizontal (width >= 60) and vertical (height >= 60)
    divider lines using directional morphological opening on subtle luminance/RGB
    gradients, capturing table row separators, header borders, and sidebar dividers.
    """
    import cv2  # type: ignore[import-not-found]

    h, w = arr.shape[:2]
    farr = arr.astype(np.float32)
    dividers: list[DetectedElement] = []
    idx = 0

    # Horizontal divider lines: thin 1-3px stripe contrasting with both above & below
    if h >= 8 and w >= 60:
        h_mask = np.zeros((h, w), dtype=np.uint8)
        diff_up2 = np.max(np.abs(farr[2:-2, :] - farr[:-4, :]), axis=2) >= 8.0
        diff_dn2 = np.max(np.abs(farr[2:-2, :] - farr[4:, :]), axis=2) >= 8.0
        h_mask[2:-2, :] = np.where(diff_up2 & diff_dn2, 255, 0).astype(np.uint8)

        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        h_opened = cv2.morphologyEx(h_mask, cv2.MORPH_OPEN, h_kernel)
        # Bridge 1-3px crossings where a vertical divider intersects a horizontal divider
        h_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
        h_joined = cv2.morphologyEx(h_opened, cv2.MORPH_CLOSE, h_bridge)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(h_joined)
        for label in range(1, num_labels):
            lx = int(stats[label, cv2.CC_STAT_LEFT])
            ly = int(stats[label, cv2.CC_STAT_TOP])
            lw = int(stats[label, cv2.CC_STAT_WIDTH])
            lh = int(stats[label, cv2.CC_STAT_HEIGHT])
            if 1 <= lh <= 3 and lw >= 60:
                dividers.append(
                    DetectedElement(
                        id=f"div-{idx}",
                        kind="CONTAINER",
                        bounds=BoundingBox(
                            x=float(lx),
                            y=float(ly),
                            width=float(lw),
                            height=float(lh),
                        ),
                        confidence=0.82,
                        corner_radius=None,
                    )
                )
                idx += 1

    # Vertical divider lines: thin 1-3px stripe contrasting with both left & right
    if w >= 8 and h >= 60:
        v_mask = np.zeros((h, w), dtype=np.uint8)
        diff_l2 = np.max(np.abs(farr[:, 2:-2] - farr[:, :-4]), axis=2) >= 8.0
        diff_r2 = np.max(np.abs(farr[:, 2:-2] - farr[:, 4:]), axis=2) >= 8.0
        v_mask[:, 2:-2] = np.where(diff_l2 & diff_r2, 255, 0).astype(np.uint8)

        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        v_opened = cv2.morphologyEx(v_mask, cv2.MORPH_OPEN, v_kernel)
        # Bridge 1-3px crossings where a horizontal divider intersects a vertical divider
        v_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        v_joined = cv2.morphologyEx(v_opened, cv2.MORPH_CLOSE, v_bridge)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(v_joined)
        for label in range(1, num_labels):
            lx = int(stats[label, cv2.CC_STAT_LEFT])
            ly = int(stats[label, cv2.CC_STAT_TOP])
            lw = int(stats[label, cv2.CC_STAT_WIDTH])
            lh = int(stats[label, cv2.CC_STAT_HEIGHT])
            if 1 <= lw <= 3 and lh >= 60:
                dividers.append(
                    DetectedElement(
                        id=f"div-{idx}",
                        kind="CONTAINER",
                        bounds=BoundingBox(
                            x=float(lx),
                            y=float(ly),
                            width=float(lw),
                            height=float(lh),
                        ),
                        confidence=0.82,
                        corner_radius=None,
                    )
                )
                idx += 1

    return dividers


def _sample_exterior_ring_median(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> Optional[np.ndarray]:
    img_h, img_w = arr.shape[:2]
    parts: list[np.ndarray] = []
    if y >= 2:
        parts.append(arr[y - 2 : y, x : x + w].reshape(-1, 3))
    if y + h + 2 <= img_h:
        parts.append(arr[y + h : y + h + 2, x : x + w].reshape(-1, 3))
    if x >= 2:
        parts.append(arr[y : y + h, x - 2 : x].reshape(-1, 3))
    if x + w + 2 <= img_w:
        parts.append(arr[y : y + h, x + w : x + w + 2].reshape(-1, 3))
    non_empty = [p for p in parts if p.size > 0]
    if not non_empty:
        return None
    return np.median(np.concatenate(non_empty, axis=0).astype(np.float32), axis=0)


def _extract_filled_primitives(
    arr: np.ndarray,
    canvas_bg_rgb: tuple[int, int, int],
) -> list[DetectedElement]:
    """
    Detect filled progress bars & neutral tracks (4 <= h <= 16, w >= 24, aspect >= 3.0),
    rounded status pills / badges / primary buttons (16 <= h <= 44, w >= 36),
    and subtle bordered input fields / search bars (28 <= h <= 56, aspect >= 2.5).
    """
    import cv2  # type: ignore[import-not-found]

    h, w = arr.shape[:2]
    canvas_area = float(w * h)
    farr = arr.astype(np.float32)
    bg_arr = np.array(canvas_bg_rgb, dtype=np.float32)

    primitives: list[DetectedElement] = []
    seen: set[tuple[int, int, int, int]] = set()
    idx = 0

    def _add_primitive(
        x: int,
        y: int,
        bw: int,
        bh: int,
        kind: ElementKind,
        radius: Optional[float],
        conf: float = 0.86,
    ) -> None:
        nonlocal idx
        key = (x, y, bw, bh)
        if key in seen:
            return
        seen.add(key)
        primitives.append(
            DetectedElement(
                id=f"prim-{idx}",
                kind=kind,
                bounds=BoundingBox(
                    x=float(x), y=float(y), width=float(bw), height=float(bh)
                ),
                confidence=conf,
                corner_radius=radius,
            )
        )
        idx += 1

    # Pass 1: High-chroma accent mask (progress bar fills, colored pills, CTA buttons)
    chroma = np.max(farr, axis=2) - np.min(farr, axis=2)
    dist_canvas = np.max(np.abs(farr - bg_arr), axis=2)
    chroma_mask = np.where((chroma >= 24.0) & (dist_canvas >= 16.0), 255, 0).astype(
        np.uint8
    )

    contours, _ = cv2.findContours(
        chroma_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 24 or bh < 4 or (bw * bh) >= canvas_area * 0.25:
            continue
        aspect = bw / max(float(bh), 1.0)
        area = float(cv2.contourArea(contour))
        fill_ratio = area / max(float(bw * bh), 1.0)

        # Progress bar accent fill
        if 4 <= bh <= 16 and bw >= 24 and aspect >= 3.0 and fill_ratio >= 0.65:
            patch = farr[y : y + bh, x : x + bw].reshape(-1, 3)
            med = np.median(patch, axis=0)
            ext_med = _sample_exterior_ring_median(arr, x, y, bw, bh)
            if ext_med is None or float(np.linalg.norm(med - ext_med)) >= 14.0:
                if float(np.mean(np.linalg.norm(patch - med, axis=1) <= 28.0)) >= 0.70:
                    _add_primitive(
                        x, y, bw, bh, "CONTAINER", round(bh / 2.0, 2), conf=0.88
                    )
            continue

        # Colored status pill / badge / primary button
        if 16 <= bh <= 44 and bw >= 36 and aspect >= 1.2 and fill_ratio >= 0.68:
            patch = farr[y : y + bh, x : x + bw].reshape(-1, 3)
            med = np.median(patch, axis=0)
            ext_med = _sample_exterior_ring_median(arr, x, y, bw, bh)
            if ext_med is not None and float(np.linalg.norm(med - ext_med)) >= 16.0:
                # Allow inner text strokes while ensuring a uniform pill surface
                if float(np.mean(np.linalg.norm(patch - med, axis=1) <= 24.0)) >= 0.52:
                    est_r = _estimate_corner_radius(arr, x, y, bw, bh)
                    radius = est_r if est_r > 0 else round(bh / 2.0, 2)
                    _add_primitive(x, y, bw, bh, "BUTTON", radius, conf=0.86)

    # Pass 2: Low-threshold edge contours for neutral progress tracks, neutral pills,
    # and subtle 1px-bordered input fields / search bars
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 10, 30)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    edge_contours, _ = cv2.findContours(
        closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in edge_contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 24 or bh < 4 or (bw * bh) >= canvas_area * 0.25:
            continue
        aspect = bw / max(float(bh), 1.0)

        # Progress bar track (neutral gray or 2-tone track + fill bar)
        if 4 <= bh <= 16 and bw >= 24 and aspect >= 3.0:
            patch = farr[y : y + bh, x : x + bw].reshape(-1, 3)
            ext_med = _sample_exterior_ring_median(arr, x, y, bw, bh)
            if ext_med is not None:
                fg_ratio = float(
                    np.mean(np.linalg.norm(patch - ext_med, axis=1) >= 10.0)
                )
                if fg_ratio >= 0.70:
                    _add_primitive(
                        x, y, bw, bh, "CONTAINER", round(bh / 2.0, 2), conf=0.84
                    )
            continue

        # Subtle bordered input field / search bar
        if 28 <= bh <= 56 and aspect >= 2.5 and _is_bordered_input(arr, x, y, bw, bh):
            est_r = _estimate_corner_radius(arr, x, y, bw, bh)
            _add_primitive(
                x, y, bw, bh, "INPUT", est_r if est_r > 0 else None, conf=0.87
            )
            continue

        # Neutral filled status pill / badge (e.g. subtle gray badge on white/dark card)
        if 16 <= bh <= 44 and bw >= 36 and aspect >= 1.2:
            patch = farr[y : y + bh, x : x + bw].reshape(-1, 3)
            med = np.median(patch, axis=0)
            ext_med = _sample_exterior_ring_median(arr, x, y, bw, bh)
            if ext_med is not None and float(np.linalg.norm(med - ext_med)) >= 16.0:
                if float(np.mean(np.linalg.norm(patch - med, axis=1) <= 22.0)) >= 0.55:
                    est_r = _estimate_corner_radius(arr, x, y, bw, bh)
                    radius = est_r if est_r > 0 else round(bh / 2.0, 2)
                    _add_primitive(x, y, bw, bh, "BUTTON", radius, conf=0.84)

    return primitives


def _divider_on_box_perimeter(
    div_box: BoundingBox,
    boxes: list[BoundingBox],
    tol: float = 3.0,
) -> bool:
    """Return True if a candidate divider line lies flush on a detected box border."""
    is_horiz = div_box.height <= 3.0
    for box in boxes:
        if box.width <= 3.0 or box.height <= 3.0:
            continue
        if is_horiz:
            near_top = abs(div_box.y - box.y) <= tol
            near_bot = abs(div_box.y2 - box.y2) <= tol
            if (near_top or near_bot) and div_box.x >= box.x - tol and div_box.x2 <= box.x2 + tol:
                return True
        else:
            near_left = abs(div_box.x - box.x) <= tol
            near_right = abs(div_box.x2 - box.x2) <= tol
            if (near_left or near_right) and div_box.y >= box.y - tol and div_box.y2 <= box.y2 + tol:
                return True
    return False


def _extract_boxes_opencv(arr: np.ndarray) -> list[tuple[int, int, int, int]]:
    import cv2  # type: ignore[import-not-found]

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    # Low Canny thresholds catch subtle light-gray card borders (#E2E8F0 on #F8FAFC)
    edges = cv2.Canny(gray, 15, 50)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def _extract_boxes_numpy(arr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Pure-NumPy 8-connected edge component extractor used as a deterministic
    CPU fallback when OpenCV is not installed. Threshold > 10 catches subtle
    light-gray card borders (e.g., #E2E8F0 on #F8FAFC).
    """
    h, w, _ = arr.shape
    farr = arr.astype(np.int16)

    edge_mask = np.zeros((h, w), dtype=bool)
    dx = np.max(np.abs(farr[:, 1:, :] - farr[:, :-1, :]), axis=2)
    dy = np.max(np.abs(farr[1:, :, :] - farr[:-1, :, :]), axis=2)
    edge_mask[:, 1:] |= dx > 10
    edge_mask[1:, :] |= dy > 10

    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(edge_mask)
    boxes: list[tuple[int, int, int, int]] = []

    neighbors = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        visited[start_y, start_x] = True
        queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
        min_x = max_x = start_x
        min_y = max_y = start_y

        while queue:
            cy, cx = queue.popleft()
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy

            for dy_off, dx_off in neighbors:
                ny, nx = cy + dy_off, cx + dx_off
                if 0 <= ny < h and 0 <= nx < w and edge_mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        boxes.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1))

    return boxes


class OpenCVContourDetector(ElementDetector):
    """
    Deterministic UI contour detector that works offline/CPU-only and in CI.
    Uses OpenCV Canny + morphological closing + approxPolyDP when installed,
    falling back to pure-NumPy edge-component analysis otherwise.
    """

    def __init__(
        self,
        min_width: int = 16,
        min_height: int = 16,
        max_canvas_coverage: float = 0.96,
    ) -> None:
        self.min_width = min_width
        self.min_height = min_height
        self.max_canvas_coverage = max_canvas_coverage

    def detect(self, image: Image.Image) -> list[DetectedElement]:
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        img_h, img_w, _ = arr.shape
        canvas_area = float(img_w * img_h)

        try:
            raw_boxes = _extract_boxes_opencv(arr)
        except ImportError:
            raw_boxes = _extract_boxes_numpy(arr)

        elements: list[DetectedElement] = []
        seen_boxes: set[tuple[int, int, int, int]] = set()

        for idx, (x, y, w, h) in enumerate(
            sorted(raw_boxes, key=lambda b: (b[1], b[0], -b[2] * b[3]))
        ):
            if w < self.min_width or h < self.min_height:
                continue
            if (w * h) / max(canvas_area, 1.0) >= self.max_canvas_coverage:
                continue

            key = (x, y, w, h)
            if key in seen_boxes:
                continue
            seen_boxes.add(key)

            patch = arr[y : y + h, x : x + w]
            kind = _classify_box(float(w), float(h), canvas_area, patch)
            if kind == "BUTTON" and _is_bordered_input(arr, x, y, w, h):
                kind = "INPUT"
            if kind == "IMAGE" and _is_circular_avatar(arr, x, y, w, h):
                radius = float(min(w, h)) / 2.0
            else:
                radius = _estimate_corner_radius(arr, x, y, w, h)

            elements.append(
                DetectedElement(
                    id=f"det-{idx}",
                    kind=kind,
                    bounds=BoundingBox(
                        x=float(x),
                        y=float(y),
                        width=float(w),
                        height=float(h),
                    ),
                    confidence=0.85,
                    corner_radius=radius if radius > 0 else None,
                )
            )

        # Merge dedicated 1px divider lines and filled primitives (progress bars,
        # status pills, and subtle bordered input fields) when OpenCV is available.
        try:
            border_pixels = np.concatenate(
                [
                    arr[:3, :, :].reshape(-1, 3),
                    arr[-3:, :, :].reshape(-1, 3),
                    arr[:, :3, :].reshape(-1, 3),
                    arr[:, -3:, :].reshape(-1, 3),
                ],
                axis=0,
            )
            bg_med = np.median(border_pixels.astype(np.float32), axis=0)
            canvas_bg_rgb = (
                int(round(bg_med[0])),
                int(round(bg_med[1])),
                int(round(bg_med[2])),
            )
            primitives = _extract_filled_primitives(arr, canvas_bg_rgb)
            dividers = _extract_divider_lines(arr)
        except ImportError:
            primitives = []
            dividers = []

        # Avoid duplicating contour boxes that already match a primitive closely
        existing_boxes = [el.bounds for el in elements]
        for prim in primitives:
            dup = False
            for el in elements:
                ix1 = max(prim.bounds.x, el.bounds.x)
                iy1 = max(prim.bounds.y, el.bounds.y)
                ix2 = min(prim.bounds.x2, el.bounds.x2)
                iy2 = min(prim.bounds.y2, el.bounds.y2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    union = prim.bounds.area + el.bounds.area - inter
                    if union > 0 and (inter / union) >= 0.75:
                        # Prefer INPUT classification when a bordered input matched a BUTTON
                        if prim.kind == "INPUT" and el.kind == "BUTTON":
                            el.kind = "INPUT"
                        dup = True
                        break
            if not dup:
                elements.append(prim)
                existing_boxes.append(prim.bounds)

        # Keep divider lines that are not redundant perimeter borders of detected boxes
        for div in dividers:
            if not _divider_on_box_perimeter(div.bounds, existing_boxes):
                elements.append(div)

        return elements


class OmniParserDetector(ElementDetector):
    """
    Adapter ready to load YOLO/OmniParser weights when VISION_MODEL_PATH is set.
    Optionally falls back to OpenCVContourDetector when model weights are absent.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        fallback_to_opencv: bool = True,
    ) -> None:
        self.model_path = model_path or os.environ.get("VISION_MODEL_PATH")
        self.fallback_to_opencv = fallback_to_opencv
        self._model = None
        self._fallback = OpenCVContourDetector()

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.model_path:
            raise RuntimeError(
                "VISION_MODEL_PATH is not configured for OmniParserDetector."
            )
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self._model = YOLO(self.model_path)
        return self._model

    def detect(self, image: Image.Image) -> list[DetectedElement]:
        if not self.model_path:
            if self.fallback_to_opencv:
                return self._fallback.detect(image)
            raise RuntimeError(
                "VISION_MODEL_PATH is not configured for OmniParserDetector."
            )

        model = self._load_model()
        predictions = model.predict(image, verbose=False)
        elements: list[DetectedElement] = []

        for result in predictions:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                elements.append(
                    DetectedElement(
                        id=f"omni-{idx}",
                        kind="CONTAINER",
                        bounds=BoundingBox(
                            x=float(x1),
                            y=float(y1),
                            width=max(0.0, float(x2 - x1)),
                            height=max(0.0, float(y2 - y1)),
                        ),
                        confidence=min(1.0, max(0.0, conf)),
                    )
                )

        return elements
