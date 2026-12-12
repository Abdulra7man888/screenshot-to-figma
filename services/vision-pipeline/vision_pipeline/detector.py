from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from typing import Optional

import numpy as np
from PIL import Image

from vision_pipeline.models import BoundingBox, DetectedElement, ElementKind, OCRRegion


class ElementDetector(ABC):
    @abstractmethod
    def detect(self, image: Image.Image) -> list[DetectedElement]:
        """Detect UI elements in the given PIL RGB image."""


def _estimate_dpi_scale(img_w: int, img_h: int) -> float:
    """
    Estimate logical pixel scale factor (1.0 for standard desktop screenshots,
    ~2.0-3.5 for high-DPI mobile screenshots like 1170x2532 or 1376x2981).
    """
    if img_h > img_w * 1.4 and img_w >= 700:
        return max(1.0, min(4.0, img_w / 430.0))
    if img_w >= 2400 and img_h >= 1400:
        return max(1.0, min(3.0, img_w / 1440.0))
    return 1.0


def _rgb_secondary_color_std(pixels: np.ndarray) -> float:
    """
    Measure color spread perpendicular to the primary RGB axis (2nd singular value).
    Monochrome anti-aliased icons (even with soft glows) lie near a 1D line in
    RGB space (~0-6), whereas multi-color photos/avatars have strong 2D/3D spread.
    """
    if pixels.shape[0] < 9:
        return 0.0
    centered = pixels - np.mean(pixels, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(float(pixels.shape[0]), 1.0)
    eigvals = np.linalg.eigvalsh(cov)
    # eigvalsh returns ascending eigenvalues [smallest, middle, largest]
    return float(np.sqrt(max(0.0, float(eigvals[1]))))


def _is_high_variance_visual(patch: np.ndarray, dpi_scale: float = 1.0) -> bool:
    """
    Detect real photos and avatars by checking interior color variance, edge
    density, multi-color richness (distinct quantized RGB buckets), and 2D RGB
    color spread so flat/2-color UI cards, monochrome icons, and line charts
    are excluded.
    """
    h, w, _ = patch.shape
    min_dim = max(20, int(round(20 * dpi_scale)))
    if h < min_dim or w < min_dim:
        return False
    # Reject ultra-wide/tall strips (e.g. 1144x40 table rows or navbars) that
    # contain mixed colored badges/avatars/bars but are never real photos.
    aspect = w / max(float(h), 1.0)
    if aspect > 4.5 or aspect < 0.22:
        return False
    pad = 2 if min(h, w) < 40 else 4
    inner = patch[pad:-pad, pad:-pad, :].astype(np.float32)
    if inner.size == 0 or inner.shape[0] < 6 or inner.shape[1] < 6:
        return False
    flat = inner.reshape(-1, 3)
    color_std = float(np.mean(np.std(flat, axis=0)))
    dx = np.max(np.abs(np.diff(inner, axis=1)), axis=2)
    dy = np.max(np.abs(np.diff(inner, axis=0)), axis=2)
    edge_density = float(np.mean(dx > 18.0) + np.mean(dy > 18.0)) / 2.0

    quantized = (flat // 16).astype(np.int32)
    packed = quantized[:, 0] * 256 + quantized[:, 1] * 16 + quantized[:, 2]
    unique_buckets = int(np.unique(packed).size)
    sec_std = _rgb_secondary_color_std(flat)

    # Small square avatars (20-56 logical px) and dimmed modal avatars or tiny
    # multi-color flag badges have fewer pixels / reduced contrast under scrims,
    # so use calibrated bucket thresholds while requiring genuine multi-hue
    # (non-1D) color spread.
    logical_max = max(h, w) / max(dpi_scale, 1.0)
    if logical_max <= 64.0:
        if 0.75 <= aspect <= 1.35:
            if (
                color_std >= 24.0
                and edge_density >= 0.08
                and unique_buckets >= 16
                and sec_std >= 11.0
            ):
                return True
            # Dimmed portrait avatars under a dark modal backdrop (mean lum < 110)
            mean_lum = float(np.mean(flat))
            if (
                mean_lum < 110.0
                and color_std >= 13.0
                and edge_density >= 0.05
                and unique_buckets >= 10
                and sec_std >= 6.5
            ):
                return True
        # Tiny multi-color flags / emblems (e.g. US flag 24x18 or 28x20)
        if (
            logical_max <= 44.0
            and 0.70 <= aspect <= 1.75
            and color_std >= 26.0
            and edge_density >= 0.08
            and unique_buckets >= 10
            and sec_std >= 16.0
        ):
            return True
        if logical_max <= 56.0:
            return False

    return (
        color_std >= 38.0
        and edge_density >= 0.08
        and unique_buckets >= 24
        and sec_std >= 12.0
    )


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


def _max_foreground_component_x_span(active: np.ndarray) -> int:
    """
    Return the widest horizontal bounding span (in pixels) of any single
    8-connected foreground component in boolean mask `active`.
    """
    if not np.any(active):
        return 0
    try:
        import cv2  # type: ignore[import-not-found]

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(
            active.astype(np.uint8) * 255, connectivity=8
        )
        if num_labels <= 1:
            return 0
        return int(np.max(stats[1:, cv2.CC_STAT_WIDTH]))
    except ImportError:
        h, w = active.shape
        visited = np.zeros((h, w), dtype=bool)
        ys, xs = np.nonzero(active)
        best_span = 0
        neighbors = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),           (0, 1),
            (1, -1),  (1, 0),  (1, 1),
        )
        for sy, sx in zip(ys.tolist(), xs.tolist()):
            if visited[sy, sx]:
                continue
            visited[sy, sx] = True
            q: deque[tuple[int, int]] = deque([(sy, sx)])
            min_x = max_x = sx
            while q:
                cy, cx = q.popleft()
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                for dy_o, dx_o in neighbors:
                    ny, nx = cy + dy_o, cx + dx_o
                    if 0 <= ny < h and 0 <= nx < w and active[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            best_span = max(best_span, max_x - min_x + 1)
        return best_span


def _is_chart_region(patch: np.ndarray, dpi_scale: float = 1.0) -> bool:
    """
    Detect dark-mode or light-mode line/area charts and compact sparklines whose
    interior is mostly uniform background with a connected foreground/accent
    curve, polyline, or axis spanning >= 25% of `inner_w` with non-trivial
    vertical variation.
    """
    h, w, _ = patch.shape
    min_w_full = int(round(100 * dpi_scale))
    min_h_full = int(round(50 * dpi_scale))
    min_w_spark = int(round(55 * dpi_scale))
    min_h_spark = int(round(22 * dpi_scale))
    if w < min_w_spark or h < min_h_spark:
        return False
    is_compact_spark = w < min_w_full or h < min_h_full
    # Reject square-ish circular buttons, avatars, and token icons (aspect ~1.0)
    aspect = w / max(float(h), 1.0)
    if aspect < (1.5 if is_compact_spark else 1.25):
        return False
    pad = 3 if is_compact_spark else 6
    inner = patch[pad:-pad, pad:-pad, :].astype(np.float32)
    inner_h, inner_w, _ = inner.shape
    if inner_h < 12 or inner_w < 32:
        return False

    # Background baseline via per-channel median of the interior
    bg_median = np.median(inner.reshape(-1, 3), axis=0)
    dist = np.max(np.abs(inner - bg_median), axis=2)
    chroma = np.max(inner, axis=2) - np.min(inner, axis=2)

    if is_compact_spark:
        # Compact sparklines (e.g. 199x82 inside dark/light holding rows) must
        # have a colorful accent curve and no solid contrasting button border.
        active = (dist >= 16.0) & (chroma >= 24.0)
        border = np.concatenate(
            [
                patch[:2, :, :].reshape(-1, 3),
                patch[-2:, :, :].reshape(-1, 3),
                patch[:, :2, :].reshape(-1, 3),
                patch[:, -2:, :].reshape(-1, 3),
            ],
            axis=0,
        ).astype(np.float32)
        if float(np.linalg.norm(np.median(border, axis=0) - bg_median)) >= 22.0:
            return False
    else:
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

    # Require at least one connected foreground component (curve, polyline, or
    # axis) spanning >= 25% of inner_w so disconnected nav icons or text words
    # on a diff strip never hallucinate as a chart.
    max_comp_span = _max_foreground_component_x_span(active)
    if float(max_comp_span) < float(inner_w) * 0.25:
        return False

    return True


def _estimate_corner_radius(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    dpi_scale: float = 1.0,
) -> float:
    """
    Estimate approximate corner radius by inspecting how far along the top-left
    diagonal pixels match the exterior corner pixel instead of the interior fill.
    Supports full circles and full pill radii at any DPI scale.
    """
    if w < 16 or h < 16:
        return 0.0
    half_min = min(w, h) // 2
    max_r = min(max(28, int(round(36 * dpi_scale))), half_min)
    if max_r < 2:
        return 0.0

    corner_px = arr[y, x].astype(np.float32)
    # Sample interior reference safely inside the corner arc
    sample_d = min(half_min, max(4, min(max_r, w // 3, h // 3)))
    inner_px = arr[y + sample_d, x + sample_d].astype(np.float32)
    diff_inner = float(np.linalg.norm(corner_px - inner_px))
    if diff_inner < 4.5:
        return 0.0
    step_thresh = min(11.0, max(3.5, diff_inner * 0.45))

    # Walk diagonal from (x, y) inward until pixel departs from exterior corner color
    diag_steps = 0
    for d in range(1, half_min):
        px = arr[y + d, x + d].astype(np.float32)
        if float(np.linalg.norm(px - corner_px)) < step_thresh:
            diag_steps += 1
        else:
            break

    if diag_steps <= 0:
        return 0.0
    # For a circle of radius r, diagonal distance from corner to arc is r * (1 - 1/sqrt(2)) ≈ 0.293 * r
    estimated = diag_steps / 0.293
    # Snap near-full circles and full pills cleanly to half their short edge,
    # BUT verify all 4 corners on near-square icons/cards so rounded squares
    # (e.g. 39x39 PulseAI logo with r=9) are NEVER falsely converted to circles.
    if estimated >= float(half_min) * 0.72:
        aspect = float(w) / max(float(h), 1.0)
        if 0.78 <= aspect <= 1.28:
            d_chk = max(2, int(round(min(w, h) * 0.132)))
            if d_chk < half_min:
                diag_pts = [
                    arr[y + d_chk, x + d_chk].astype(np.float32),
                    arr[y + d_chk, x + w - 1 - d_chk].astype(np.float32),
                    arr[y + h - 1 - d_chk, x + d_chk].astype(np.float32),
                    arr[y + h - 1 - d_chk, x + w - 1 - d_chk].astype(np.float32),
                ]
                ext_corners = [
                    arr[y, x].astype(np.float32),
                    arr[y, x + w - 1].astype(np.float32),
                    arr[y + h - 1, x].astype(np.float32),
                    arr[y + h - 1, x + w - 1].astype(np.float32),
                ]
                circle_corner_hits = sum(
                    1
                    for dp, ec in zip(diag_pts, ext_corners)
                    if float(np.linalg.norm(dp - ec)) < step_thresh
                )
                if circle_corner_hits < 3:
                    # Confirmed rounded-square, NOT a true circle
                    return float(
                        min(max_r, max(4.0, round(min(estimated, half_min * 0.56) / 2.0) * 2.0))
                    )
        return float(round(min(w, h) / 2.0, 2))
    return float(min(max_r, round(estimated / 2.0) * 2.0))


def _is_solid_flat_rect(patch: np.ndarray) -> bool:
    """
    Return True when `patch` is a large or dark-translucent sharp-cornered
    uniform rectangle (e.g. Order Book depth bar) rather than a small bright
    square icon.
    """
    ph, pw = patch.shape[:2]
    if ph < 20 or pw < 20:
        return False
    f = patch[:, :, :3].astype(np.float32)
    inner = f[3:-3, 3:-3].reshape(-1, 3)
    if inner.shape[0] < 16:
        return False
    med = np.median(inner, axis=0)
    lum = float(0.2126 * med[0] + 0.7152 * med[1] + 0.0722 * med[2])
    # Keep small bright square icons (e.g. 32x32 #10B981) as ICON; target
    # translucent dark depth bars (lum <= 105) or larger solid blocks (>= 56px).
    if max(pw, ph) < 56 and lum > 105.0:
        return False
    uniform = float(np.mean(np.linalg.norm(inner - med, axis=1) <= 18.0))
    if uniform < 0.72:
        return False
    # All 4 outer corners match the uniform interior fill (sharp rectangle)
    corners = np.array([f[1, 1], f[1, pw - 2], f[ph - 2, 1], f[ph - 2, pw - 2]], dtype=np.float32)
    return float(np.mean(np.linalg.norm(corners - med, axis=1) <= 22.0)) >= 0.75


def _cluster_coords(values: Sequence[float], tol: float = 4.0) -> list[float]:
    """Group sorted 1D coordinates within `tol` pixels and return cluster centers."""
    if not values:
        return []
    ordered = sorted(values)
    clusters: list[list[float]] = [[ordered[0]]]
    for v in ordered[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [sum(c) / float(len(c)) for c in clusters]


def _mark_grid_cells(
    boxes: Sequence[tuple[int, int, int, int]],
    size_tol: int = 4,
    edge_gap_tol: int = 2,
) -> set[int]:
    """
    Identify 2D grid tessellations (e.g. weekly calendar grids, data grids) of
    >= 4 rectangles with matching width (±4px) and height (±4px) sharing edges
    (gap <= 2px) across >= 2 rows and >= 2 columns. Returns the set of box
    indices that belong to a 2D grid and must be forced to `CONTAINER`.
    """
    n = len(boxes)
    if n < 4:
        return set()

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        x1, y1, w1, h1 = boxes[i]
        for j in range(i + 1, n):
            x2, y2, w2, h2 = boxes[j]
            if abs(w1 - w2) > size_tol or abs(h1 - h2) > size_tol:
                continue
            # Horizontally adjacent on same row (sharing left/right edge)
            horiz_adj = (
                abs(y1 - y2) <= size_tol
                and (
                    abs((x1 + w1) - x2) <= edge_gap_tol
                    or abs((x2 + w2) - x1) <= edge_gap_tol
                )
            )
            # Vertically adjacent in same column (sharing top/bottom edge)
            vert_adj = (
                abs(x1 - x2) <= size_tol
                and (
                    abs((y1 + h1) - y2) <= edge_gap_tol
                    or abs((y2 + h2) - y1) <= edge_gap_tol
                )
            )
            if horiz_adj or vert_adj:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    grid_indices: set[int] = set()
    components: list[list[int]] = []

    for i in range(n):
        if visited[i] or not adj[i]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([i])
        visited[i] = True
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
        components.append(comp)
        if len(comp) >= 4:
            rows = _cluster_coords([float(boxes[k][1]) for k in comp], tol=float(size_tol))
            cols = _cluster_coords([float(boxes[k][0]) for k in comp], tol=float(size_tol))
            if len(rows) >= 2 and len(cols) >= 2:
                grid_indices.update(comp)

    # Also catch interrupted rows of the same 2D grid (e.g. a calendar row
    # separated from another row by event cards) where multiple edge-sharing
    # strips of matching (w ± 4, h ± 4) cells align across >= 2 shared columns
    # and >= 2 distinct rows.
    remaining_strips = [
        comp for comp in components if len(comp) >= 2 and not any(k in grid_indices for k in comp)
    ]
    if remaining_strips:
        # Group all edge-sharing components (both already-marked and remaining)
        # by matching representative (w, h)
        all_strips = [comp for comp in components if len(comp) >= 2]
        for comp in remaining_strips:
            rep_w = float(np.median([boxes[k][2] for k in comp]))
            rep_h = float(np.median([boxes[k][3] for k in comp]))
            comp_xs = _cluster_coords([float(boxes[k][0]) for k in comp], tol=float(size_tol))
            same_size_members: list[int] = []
            for other in all_strips:
                ow = float(np.median([boxes[k][2] for k in other]))
                oh = float(np.median([boxes[k][3] for k in other]))
                if abs(rep_w - ow) <= size_tol and abs(rep_h - oh) <= size_tol:
                    same_size_members.extend(other)
            if len(same_size_members) >= 4:
                rows = _cluster_coords(
                    [float(boxes[k][1]) for k in same_size_members], tol=float(size_tol)
                )
                other_xs = _cluster_coords(
                    [float(boxes[k][0]) for k in same_size_members if k not in comp],
                    tol=float(size_tol),
                )
                shared_cols = sum(
                    1
                    for cx in comp_xs
                    if any(abs(cx - ox) <= float(size_tol) for ox in other_xs)
                )
                if len(rows) >= 2 and shared_cols >= 2:
                    grid_indices.update(comp)

    return grid_indices


def _classify_box(
    width: float,
    height: float,
    canvas_area: float,
    patch: np.ndarray,
    dpi_scale: float = 1.0,
    *,
    x: Optional[float] = None,
    y: Optional[float] = None,
    img_w: Optional[int] = None,
    img_h: Optional[int] = None,
    has_contrasting_fill: Optional[bool] = None,
    has_ocr_or_icon_child: Optional[bool] = None,
) -> ElementKind:
    area = width * height
    aspect = width / max(height, 1.0)
    icon_max = 48.0 * dpi_scale
    btn_min_h = 24.0 * dpi_scale
    btn_max_h = 64.0 * dpi_scale

    # Detect portrait avatars / rich photos BEFORE forcing <= 48px boxes to ICON
    if _is_high_variance_visual(patch, dpi_scale=dpi_scale) and area < canvas_area * 0.6:
        return "IMAGE"
    if (
        width <= icon_max
        and height <= icon_max
        and (
            (0.6 <= aspect <= 1.65)
            or (width <= 28.0 * dpi_scale and 0.45 <= aspect <= 2.15)
        )
        and not (
            min(width, height) >= 22.0 * dpi_scale
            and _is_solid_flat_rect(patch)
        )
    ):
        return "ICON"

    in_chrome_band = False
    if y is not None and img_h is not None and img_h > 0:
        if y <= float(img_h) * 0.10:
            in_chrome_band = True
        if img_w is not None and img_h > img_w * 1.4 and y >= float(img_h) * 0.85:
            in_chrome_band = True

    if (
        not in_chrome_band
        and area < canvas_area * 0.6
        and width >= 55.0 * dpi_scale
        and height >= 22.0 * dpi_scale
        and _is_chart_region(patch, dpi_scale=dpi_scale)
    ):
        return "CHART"
    if btn_min_h <= height <= btn_max_h and aspect >= 1.6 and area < canvas_area * 0.25:
        if has_contrasting_fill is False and not has_ocr_or_icon_child:
            return "CONTAINER"
        return "BUTTON"
    return "CONTAINER"


def _is_bordered_input(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    dpi_scale: float = 1.0,
) -> bool:
    """
    Detect bordered input fields / search bars (28 <= h <= 56 logical px, aspect >= 2.5)
    with a distinct 1-2px perimeter border and an interior fill close to the
    surrounding surface (distinguishing inputs from solid high-contrast CTA buttons).
    """
    img_h, img_w = arr.shape[:2]
    if not (int(round(28 * dpi_scale)) <= h <= int(round(56 * dpi_scale))):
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


def _divider_overlaps_ocr_band(
    lx: float,
    ly: float,
    lw: float,
    lh: float,
    ocr_boxes: Sequence[BoundingBox],
    min_y_overlap: float = 0.30,
) -> bool:
    """
    Return True if a 1px-3px horizontal divider's vertical band overlaps an OCR
    text bounding box (`y_overlap / lh > 0.30`) within the same horizontal span.
    """
    if lh <= 0.0 or not ocr_boxes:
        return False
    lx2 = lx + lw
    ly2 = ly + lh
    for ob in ocr_boxes:
        if min(lx2, ob.x2) <= max(lx, ob.x):
            continue
        y_ov = min(ly2, ob.y2) - max(ly, ob.y)
        if y_ov > 0.0 and (y_ov / max(lh, 1.0)) > min_y_overlap:
            return True
    return False


def _divider_flush_with_container(
    lx: float,
    ly: float,
    lw: float,
    container_boxes: Sequence[BoundingBox],
    edge_tol: float = 6.0,
) -> bool:
    """
    Return True if a horizontal divider aligns flush with the left and right
    edges of an enclosing container box.
    """
    lx2 = lx + lw
    for cb in container_boxes:
        if cb.width < 60.0 or cb.height <= 6.0:
            continue
        if (
            cb.y <= ly <= cb.y2
            and abs(lx - cb.x) <= edge_tol
            and abs(lx2 - cb.x2) <= edge_tol
        ):
            return True
    return False


def _extract_divider_lines(
    arr: np.ndarray,
    container_boxes: Sequence[BoundingBox] = (),
    ocr_boxes: Sequence[BoundingBox] = (),
) -> list[DetectedElement]:
    """
    Detect thin 1px-3px horizontal and vertical (height >= 60) divider lines
    using directional morphological opening on >= 12.0 RGB gradients, requiring
    horizontal dividers to span >= max(60, int(w * 0.15)) (or sit flush with an
    enclosing container's left/right edges) and rejecting horizontal divider noise
    overlapping OCR text bands.
    """
    import cv2  # type: ignore[import-not-found]

    h, w = arr.shape[:2]
    farr = arr.astype(np.float32)
    dividers: list[DetectedElement] = []
    idx = 0

    # Horizontal divider lines: thin 1-3px stripe contrasting (>= 12.0 RGB) with both above & below
    if h >= 8 and w >= 60:
        h_mask = np.zeros((h, w), dtype=np.uint8)
        diff_up2 = np.max(np.abs(farr[2:-2, :] - farr[:-4, :]), axis=2) >= 12.0
        diff_dn2 = np.max(np.abs(farr[2:-2, :] - farr[4:, :]), axis=2) >= 12.0
        h_mask[2:-2, :] = np.where(diff_up2 & diff_dn2, 255, 0).astype(np.uint8)

        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        h_opened = cv2.morphologyEx(h_mask, cv2.MORPH_OPEN, h_kernel)
        # Bridge 1-3px crossings where a vertical divider intersects a horizontal divider
        h_bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
        h_joined = cv2.morphologyEx(h_opened, cv2.MORPH_CLOSE, h_bridge)
        min_horiz_w = max(60, int(w * 0.15))
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(h_joined)
        for label in range(1, num_labels):
            lx = int(stats[label, cv2.CC_STAT_LEFT])
            ly = int(stats[label, cv2.CC_STAT_TOP])
            lw = int(stats[label, cv2.CC_STAT_WIDTH])
            lh = int(stats[label, cv2.CC_STAT_HEIGHT])
            if not (1 <= lh <= 3 and lw >= 60):
                continue
            if lw < min_horiz_w and not _divider_flush_with_container(
                float(lx), float(ly), float(lw), container_boxes
            ):
                continue
            if _divider_overlaps_ocr_band(
                float(lx), float(ly), float(lw), float(lh), ocr_boxes
            ):
                continue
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

    # Vertical divider lines: thin 1-3px stripe contrasting (>= 12.0 RGB) with both left & right
    if w >= 8 and h >= 60:
        v_mask = np.zeros((h, w), dtype=np.uint8)
        diff_l2 = np.max(np.abs(farr[:, 2:-2] - farr[:, :-4]), axis=2) >= 12.0
        diff_r2 = np.max(np.abs(farr[:, 2:-2] - farr[:, 4:]), axis=2) >= 12.0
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
    dpi_scale: float = 1.0,
) -> list[DetectedElement]:
    """
    Detect filled progress bars & neutral tracks, rounded status pills / badges
    / primary buttons, and subtle bordered input fields / search bars using
    DPI-scaled thresholds so retina mobile card borders are not fragmented into
    fake progress bars.
    """
    import cv2  # type: ignore[import-not-found]

    h, w = arr.shape[:2]
    canvas_area = float(w * h)
    farr = arr.astype(np.float32)
    bg_arr = np.array(canvas_bg_rgb, dtype=np.float32)

    bar_min_h = max(4, int(round(4 * dpi_scale)))
    bar_max_h = max(16, int(round(16 * dpi_scale)))
    bar_min_w = max(24, int(round(24 * dpi_scale)))
    bar_accent_min_w = max(14, int(round(14 * dpi_scale)))
    pill_min_h = max(16, int(round(16 * dpi_scale)))
    pill_max_h = max(48, int(round(48 * dpi_scale)))
    pill_min_w = max(28, int(round(28 * dpi_scale)))
    inp_min_h = max(28, int(round(28 * dpi_scale)))
    inp_max_h = max(56, int(round(56 * dpi_scale)))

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
    chroma_mask = np.where((chroma >= 20.0) & (dist_canvas >= 14.0), 255, 0).astype(
        np.uint8
    )

    contours, _ = cv2.findContours(
        chroma_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < bar_accent_min_w or bh < bar_min_h or (bw * bh) >= canvas_area * 0.25:
            continue
        aspect = bw / max(float(bh), 1.0)
        area = float(cv2.contourArea(contour))
        fill_ratio = area / max(float(bw * bh), 1.0)

        # Progress bar accent fill (allow short 10% fills with aspect >= 1.5)
        if bar_min_h <= bh <= bar_max_h and bw >= bar_accent_min_w and aspect >= 1.5 and fill_ratio >= 0.65:
            patch = farr[y : y + bh, x : x + bw].reshape(-1, 3)
            med = np.median(patch, axis=0)
            ext_med = _sample_exterior_ring_median(arr, x, y, bw, bh)
            if ext_med is None or float(np.linalg.norm(med - ext_med)) >= 14.0:
                if float(np.mean(np.linalg.norm(patch - med, axis=1) <= 28.0)) >= 0.70:
                    _add_primitive(
                        x, y, bw, bh, "CONTAINER", round(bh / 2.0, 2), conf=0.88
                    )
            continue

        # Colored status pill / badge / primary button (including short badges like "Over")
        if pill_min_h <= bh <= pill_max_h and bw >= pill_min_w and aspect >= 1.2 and fill_ratio >= 0.65:
            patch = farr[y : y + bh, x : x + bw].reshape(-1, 3)
            med = np.median(patch, axis=0)
            ext_med = _sample_exterior_ring_median(arr, x, y, bw, bh)
            if ext_med is not None and float(np.linalg.norm(med - ext_med)) >= 12.0:
                # Allow inner text strokes while ensuring a uniform pill surface
                if float(np.mean(np.linalg.norm(patch - med, axis=1) <= 24.0)) >= 0.50:
                    est_r = _estimate_corner_radius(arr, x, y, bw, bh, dpi_scale=dpi_scale)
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
        if bw < bar_min_w or bh < bar_min_h or (bw * bh) >= canvas_area * 0.25:
            continue
        aspect = bw / max(float(bh), 1.0)

        # Progress bar track (neutral gray or 2-tone track + fill bar).
        # Skip the top mobile status bar (y < 4.5% of height on portrait screens)
        # so curved retina Wi-Fi arcs (e.g. 60x19) are not turned into solid bars.
        in_mobile_status_bar = h > w * 1.4 and y < int(h * 0.045)
        if not in_mobile_status_bar and bar_min_h <= bh <= bar_max_h and bw >= bar_min_w and aspect >= 3.0:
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
        if inp_min_h <= bh <= inp_max_h and aspect >= 2.5 and _is_bordered_input(arr, x, y, bw, bh, dpi_scale=dpi_scale):
            est_r = _estimate_corner_radius(arr, x, y, bw, bh)
            _add_primitive(
                x, y, bw, bh, "INPUT", est_r if est_r > 0 else None, conf=0.87
            )
            continue

        # Neutral filled status pill / badge or elevated tooltip card
        # (skip top mobile status bar so Wi-Fi/signal arcs stay crisp icons).
        if not in_mobile_status_bar and pill_min_h <= bh <= pill_max_h and bw >= pill_min_w and aspect >= 1.2:
            patch2d = farr[y : y + bh, x : x + bw]
            patch = patch2d.reshape(-1, 3)
            med = np.median(patch, axis=0)
            ext_med = _sample_exterior_ring_median(arr, x, y, bw, bh)
            if ext_med is not None:
                ext_diff = float(np.linalg.norm(med - ext_med))
                uniform_ratio = float(
                    np.mean(np.linalg.norm(patch - med, axis=1) <= 22.0)
                )
                if ext_diff >= 18.0 and uniform_ratio >= 0.55:
                    est_r = _estimate_corner_radius(arr, x, y, bw, bh, dpi_scale=dpi_scale)
                    radius = est_r if est_r > 0 else round(bh / 2.0, 2)
                    _add_primitive(x, y, bw, bh, "BUTTON", radius, conf=0.84)
                elif (
                    aspect >= 1.8
                    and bw >= int(round(64 * dpi_scale))
                    and uniform_ratio >= 0.60
                ):
                    border = np.concatenate(
                        [
                            patch2d[:2, :, :].reshape(-1, 3),
                            patch2d[-2:, :, :].reshape(-1, 3),
                            patch2d[:, :2, :].reshape(-1, 3),
                            patch2d[:, -2:, :].reshape(-1, 3),
                        ],
                        axis=0,
                    )
                    border_distinct = float(
                        np.mean(np.linalg.norm(border - med, axis=1) >= 10.0)
                    )
                    if border_distinct >= 0.40:
                        est_r = _estimate_corner_radius(
                            arr, x, y, bw, bh, dpi_scale=dpi_scale
                        )
                        _add_primitive(
                            x, y, bw, bh, "CONTAINER", est_r if est_r > 0 else 8.0, conf=0.84
                        )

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


def _trim_canvas_bleed(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    canvas_bg_rgb: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    """
    If a wide card's contour accidentally bridged into a full-width horizontal
    divider (e.g. AAPL card touching the bottom tab-bar border so x=0, w=img_w),
    trim pure canvas-background side margins back to the real card edges.
    """
    img_h, img_w = arr.shape[:2]
    if h < 40 or w < int(img_w * 0.85) or (x > 2 and x + w < img_w - 2):
        return (x, y, w, h)

    # Exclude top/bottom 8px strip where a full-width divider line may touch
    row_top = min(y + h - 1, y + max(6, min(14, h // 6)))
    row_bot = max(row_top + 1, y + h - max(8, min(18, h // 5)))
    band = arr[row_top:row_bot, x : x + w].astype(np.float32)
    if band.shape[0] < 12 or band.shape[1] < 80:
        return (x, y, w, h)

    bg = np.array(canvas_bg_rgb, dtype=np.float32)
    col_bg_ratio = np.mean(np.linalg.norm(band - bg, axis=2) <= 12.0, axis=0)

    left_trim = 0
    while left_trim < w // 3 and col_bg_ratio[left_trim] >= 0.90:
        left_trim += 1

    right_trim = 0
    while right_trim < w // 3 and col_bg_ratio[w - 1 - right_trim] >= 0.90:
        right_trim += 1

    if left_trim >= 12 or right_trim >= 12:
        new_x = x + left_trim
        new_w = w - left_trim - right_trim
        if new_w >= 60:
            return (new_x, y, new_w, h)
    return (x, y, w, h)


def _refine_card_bounds(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> tuple[int, int, int, int]:
    """
    Trim up to 3px of exterior background padding around a card/input contour
    introduced by morphological closing so card sizes match screenshot edges.
    """
    img_h, img_w = arr.shape[:2]
    if w < 16 or h < 16 or (w >= img_w - 2 and h >= img_h - 2):
        return (x, y, w, h)

    ext_med = _sample_exterior_ring_median(arr, x, y, w, h)
    if ext_med is None:
        return (x, y, w, h)

    farr = arr.astype(np.float32)
    x1, y1, x2, y2 = x, y, x + w, y + h
    max_trim = 3

    for _ in range(max_trim):
        if y2 - y1 <= 24:
            break
        row = farr[y1, x1:x2]
        if float(np.mean(np.linalg.norm(row - ext_med, axis=1) <= 8.0)) >= 0.88:
            y1 += 1
        else:
            break
    for _ in range(max_trim):
        if y2 - y1 <= 24:
            break
        row = farr[y2 - 1, x1:x2]
        if float(np.mean(np.linalg.norm(row - ext_med, axis=1) <= 8.0)) >= 0.88:
            y2 -= 1
        else:
            break
    for _ in range(max_trim):
        if x2 - x1 <= 36:
            break
        col = farr[y1:y2, x1]
        if float(np.mean(np.linalg.norm(col - ext_med, axis=1) <= 8.0)) >= 0.88:
            x1 += 1
        else:
            break
    for _ in range(max_trim):
        if x2 - x1 <= 36:
            break
        col = farr[y1:y2, x2 - 1]
        if float(np.mean(np.linalg.norm(col - ext_med, axis=1) <= 8.0)) >= 0.88:
            x2 -= 1
        else:
            break

    return (x1, y1, x2 - x1, y2 - y1)


def _snap_card_to_outer_border(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    dpi_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """
    When a dark-mode or subtle light-mode card's Canny contour stops 4-14px
    short of its real rounded 1px outer border (causing missing strokes, r=0
    corners, and stray 1px hairline dividers), walk each side outward through
    matching interior-fill rows/cols until snapping onto the true outer border.
    """
    img_h, img_w = arr.shape[:2]
    if w < int(round(100 * dpi_scale)) or h < int(round(40 * dpi_scale)):
        return (x, y, w, h)
    if w >= img_w - 6 and h >= img_h - 6:
        return (x, y, w, h)

    farr = arr.astype(np.float32)
    inset = max(4, min(10, min(w, h) // 6))
    inner = farr[y + inset : y + h - inset, x + inset : x + w - inset].reshape(-1, 3)
    if inner.shape[0] < 32:
        return (x, y, w, h)

    # Quantized 3D mode recovers exact flat card fill even with charts/text inside
    q = np.clip((inner // 4).astype(np.int32), 0, 63)
    packed = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, counts = np.unique(packed, return_counts=True)
    top_v = int(vals[int(np.argmax(counts))])
    peak = np.array(
        [(top_v // 4096) * 4 + 2, ((top_v // 64) % 64) * 4 + 2, (top_v % 64) * 4 + 2],
        dtype=np.float32,
    )
    near = inner[np.linalg.norm(inner - peak, axis=1) <= 10.0]
    card_bg = np.median(near, axis=0) if near.shape[0] >= 8 else np.median(inner, axis=0)

    max_expand = max(6, int(round(16 * dpi_scale)))
    x1, y1, x2, y2 = x, y, x + w, y + h

    def _strip_matches_card(strip: np.ndarray) -> bool:
        # Tight <= 5.0 RGB tolerance ensures a #FFFFFF card never walks out
        # across a #F8FAFC canvas (dist=9.1) while smoothly walking dark-mode
        # #141821 card interiors up to their #262E3D 1px border.
        return float(np.mean(np.linalg.norm(strip - card_bg, axis=1) <= 5.0)) >= 0.78

    def _strip_is_border(strip: np.ndarray, outer_strip: np.ndarray) -> bool:
        d_in = np.linalg.norm(strip - card_bg, axis=1)
        d_out = np.linalg.norm(strip - outer_strip, axis=1)
        return float(np.mean((d_in >= 11.0) & (d_out >= 11.0))) >= 0.55

    # Expand TOP only if current top edge is still interior card fill (not already on a border)
    mx1, mx2 = x1 + max(4, (x2 - x1) // 5), x2 - max(4, (x2 - x1) // 5)
    if mx2 > mx1 + 12:
        if _strip_matches_card(farr[y1, mx1:mx2]):
            for _ in range(max_expand):
                if y1 <= 2:
                    break
                cand = farr[y1 - 1, mx1:mx2]
                if _strip_matches_card(cand):
                    y1 -= 1
                elif y1 >= 3 and _strip_is_border(cand, farr[y1 - 3, mx1:mx2]):
                    y1 -= 1
                    break
                else:
                    break
        # Expand BOTTOM only if current bottom edge is still interior card fill
        if _strip_matches_card(farr[y2 - 1, mx1:mx2]):
            for _ in range(max_expand):
                if y2 >= img_h - 2:
                    break
                cand = farr[y2, mx1:mx2]
                if _strip_matches_card(cand):
                    y2 += 1
                elif y2 + 2 < img_h and _strip_is_border(cand, farr[y2 + 2, mx1:mx2]):
                    y2 += 1
                    break
                else:
                    break

    # Expand LEFT & RIGHT only if current edge is still interior card fill
    my1, my2 = y1 + max(4, (y2 - y1) // 5), y2 - max(4, (y2 - y1) // 5)
    if my2 > my1 + 12:
        if _strip_matches_card(farr[my1:my2, x1]):
            for _ in range(max_expand):
                if x1 <= 2:
                    break
                cand = farr[my1:my2, x1 - 1]
                if _strip_matches_card(cand):
                    x1 -= 1
                elif x1 >= 3 and _strip_is_border(cand, farr[my1:my2, x1 - 3]):
                    x1 -= 1
                    break
                else:
                    break
        if _strip_matches_card(farr[my1:my2, x2 - 1]):
            for _ in range(max_expand):
                if x2 >= img_w - 2:
                    break
                cand = farr[my1:my2, x2]
                if _strip_matches_card(cand):
                    x2 += 1
                elif x2 + 2 < img_w and _strip_is_border(cand, farr[my1:my2, x2 + 2]):
                    x2 += 1
                    break
                else:
                    break

    return (x1, y1, x2 - x1, y2 - y1)


def _extract_surface_panes(
    arr: np.ndarray,
    dividers: list[DetectedElement],
    canvas_bg_rgb: tuple[int, int, int],
    dpi_scale: float = 1.0,
) -> tuple[list[DetectedElement], Optional[float]]:
    """
    Partition multi-surface layouts (e.g. desktop white sidebar + white header
    + #F9FAFC main content pane, or mobile elevated bottom action bar) along
    structural full-span dividers so every background region keeps its true
    surface color instead of collapsing into one uniform root fill.
    Returns `(surface_panes, sidebar_x_divider)`.
    """
    img_h, img_w = arr.shape[:2]
    farr = arr.astype(np.float32)
    canvas_vec = np.array(canvas_bg_rgb, dtype=np.float32)

    # 1. Detect a structural vertical sidebar divider (e.g. x ≈ 248 on 1440px desktop)
    sidebar_x: Optional[float] = None
    if img_w >= img_h * 1.1:
        v_divs = [
            d
            for d in dividers
            if d.bounds.width <= 3.0
            and d.bounds.height >= img_h * 0.65
            and img_w * 0.10 <= d.bounds.x <= img_w * 0.35
        ]
        if v_divs:
            best_v = max(v_divs, key=lambda d: d.bounds.height)
            sidebar_x = best_v.bounds.x + best_v.bounds.width
        else:
            # Also check for a full-height subtle 1px vertical step/border in 10%..35% width
            x_lo, x_hi = int(img_w * 0.10), int(img_w * 0.35)
            if x_hi > x_lo + 4:
                step_v = np.max(
                    np.abs(farr[:, x_lo + 1 : x_hi + 1] - farr[:, x_lo - 1 : x_hi - 1]),
                    axis=2,
                )
                col_ratio = np.mean(step_v >= 6.0, axis=0)
                best_c = int(np.argmax(col_ratio))
                if float(col_ratio[best_c]) >= 0.72:
                    sidebar_x = float(x_lo + best_c + 1)

    panes: list[DetectedElement] = []
    content_x1 = int(round(sidebar_x)) if sidebar_x is not None else 0
    content_w = img_w - content_x1

    def _pane_gutter_rgb(x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
        """Sample the 3px inner perimeter + top/bottom edge gutter of a pane."""
        sub = farr[y1:y2, x1:x2]
        sh, sw = sub.shape[:2]
        if sh < 12 or sw < 12:
            return canvas_vec
        b = max(3, min(14, sh // 12, sw // 12))
        gutter = np.concatenate(
            [
                sub[2 : 2 + b, 4:-4].reshape(-1, 3),
                sub[sh - 2 - b : sh - 2, 4:-4].reshape(-1, 3),
                sub[4:-4, 2 : 2 + b].reshape(-1, 3),
                sub[4:-4, sw - 2 - b : sw - 2].reshape(-1, 3),
            ],
            axis=0,
        )
        q = np.clip((gutter // 4).astype(np.int32), 0, 63)
        packed = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
        vals, counts = np.unique(packed, return_counts=True)
        top_v = int(vals[int(np.argmax(counts))])
        peak = np.array(
            [(top_v // 4096) * 4 + 2, ((top_v // 64) % 64) * 4 + 2, (top_v % 64) * 4 + 2],
            dtype=np.float32,
        )
        near = gutter[np.linalg.norm(gutter - peak, axis=1) <= 8.0]
        return np.median(near, axis=0) if near.shape[0] >= 8 else np.median(gutter, axis=0)

    # 2. Detect top header divider (within content area) and bottom action bar divider
    top_h_divs = [
        d
        for d in dividers
        if d.bounds.height <= 3.0
        and d.bounds.width >= content_w * 0.65
        and d.bounds.x2 >= content_x1 + content_w * 0.70
        and img_h * 0.04 <= d.bounds.y <= img_h * 0.18
    ]
    header_y = (
        int(round(max(top_h_divs, key=lambda d: d.bounds.width).bounds.y2))
        if top_h_divs
        else 0
    )

    if sidebar_x is not None and content_w >= 200:
        # Check sidebar surface vs canvas
        sb_rgb = _pane_gutter_rgb(0, 0, content_x1, img_h)
        if float(np.linalg.norm(sb_rgb - canvas_vec)) >= 4.0:
            panes.append(
                DetectedElement(
                    id="pane-sidebar",
                    kind="CONTAINER",
                    bounds=BoundingBox(x=0.0, y=0.0, width=float(content_x1), height=float(img_h)),
                    confidence=0.92,
                )
            )
        # Check main content pane (below header_y, right of sidebar_x)
        main_y1 = header_y if header_y >= 24 else 0
        main_rgb = _pane_gutter_rgb(content_x1, main_y1, img_w, img_h)
        if float(np.linalg.norm(main_rgb - canvas_vec)) >= 4.0:
            panes.append(
                DetectedElement(
                    id="pane-main",
                    kind="CONTAINER",
                    bounds=BoundingBox(
                        x=float(content_x1),
                        y=float(main_y1),
                        width=float(content_w),
                        height=float(img_h - main_y1),
                    ),
                    confidence=0.92,
                )
            )
        if header_y >= 24:
            top_rgb = _pane_gutter_rgb(content_x1, 0, img_w, header_y)
            if float(np.linalg.norm(top_rgb - canvas_vec)) >= 4.0:
                panes.append(
                    DetectedElement(
                        id="pane-topbar",
                        kind="CONTAINER",
                        bounds=BoundingBox(
                            x=float(content_x1),
                            y=0.0,
                            width=float(content_w),
                            height=float(header_y),
                        ),
                        confidence=0.92,
                    )
                )

    # 3. Mobile elevated bottom bar (e.g. BTC/USD Buy/Sell bar or bottom nav bar)
    if img_h > img_w * 1.3:
        bot_divs = [
            d
            for d in dividers
            if d.bounds.height <= 3.0
            and d.bounds.width >= img_w * 0.85
            and img_h * 0.82 <= d.bounds.y <= img_h * 0.94
        ]
        if bot_divs:
            by1 = int(round(min(bot_divs, key=lambda d: d.bounds.y).bounds.y2))
            if img_h - by1 >= int(round(48 * dpi_scale)):
                bot_rgb = _pane_gutter_rgb(0, by1, img_w, img_h)
                if float(np.linalg.norm(bot_rgb - canvas_vec)) >= 5.0:
                    panes.append(
                        DetectedElement(
                            id="pane-bottombar",
                            kind="CONTAINER",
                            bounds=BoundingBox(
                                x=0.0,
                                y=float(by1),
                                width=float(img_w),
                                height=float(img_h - by1),
                            ),
                            confidence=0.90,
                        )
                    )

    return panes, sidebar_x


def _extract_grouped_micro_icons(
    arr: np.ndarray,
    dpi_scale: float,
    existing_boxes: list[BoundingBox],
) -> list[DetectedElement]:
    """
    Group closely spaced thin strokes (width/height < 16px individually, e.g.
    3-bar Analytics icon, 4-bar status Signal icon, Contactless waves, small
    dropdown chevrons) into unified ICON bounding boxes using local contrast
    and compact morphological grouping.
    """
    import cv2  # type: ignore[import-not-found]

    img_h, img_w = arr.shape[:2]
    k_bg = max(15, int(round(17 * dpi_scale)) | 1)
    bg_est = cv2.medianBlur(arr, min(k_bg, 51))
    diff = np.linalg.norm(arr.astype(np.float32) - bg_est.astype(np.float32), axis=2)
    # Use a slightly lower contrast gate on 1x desktop UIs so subtle #94A3B8
    # icons (search magnifier, calendar, dropdown chevrons, sort ↕, ⋮ menu) are caught.
    fg_thresh = 18.0 if dpi_scale <= 1.25 else 24.0
    fg = (diff >= fg_thresh).astype(np.uint8) * 255
    # Capture dimmer status-bar signal bars (e.g. dimmed modal backdrop on Swap)
    if img_h > img_w * 1.4:
        sb_h = max(16, int(img_h * 0.055))
        fg[:sb_h, :] = np.where(diff[:sb_h, :] >= 16.0, 255, fg[:sb_h, :]).astype(np.uint8)

    # Keep only small individual stroke components (thin bars, arcs, dots)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    max_stroke_w = max(20, int(round(18 * dpi_scale)))
    max_stroke_h = max(34, int(round(32 * dpi_scale)))
    small_mask = np.zeros((img_h, img_w), dtype=np.uint8)
    for lbl in range(1, num_labels):
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if 2 <= cw <= max_stroke_w and 2 <= ch <= max_stroke_h and area >= 4:
            # Focus on components that were too small for standard min_width=16
            if cw < 16 or ch < 16:
                small_mask[labels == lbl] = 255

    if int(np.count_nonzero(small_mask)) == 0:
        return []

    gap_x = max(7, int(round(7 * dpi_scale)) | 1)
    gap_y = max(5, int(round(5 * dpi_scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gap_x, gap_y))
    grouped = cv2.dilate(small_mask, kernel, iterations=1)

    g_num, _, g_stats, _ = cv2.connectedComponentsWithStats(grouped)
    min_icon = max(7, int(round(8 * dpi_scale)))
    max_icon = max(38, int(round(38 * dpi_scale)))
    pad_x = gap_x // 2
    pad_y = gap_y // 2

    micro_icons: list[DetectedElement] = []
    idx = 0
    for lbl in range(1, g_num):
        gx = max(0, int(g_stats[lbl, cv2.CC_STAT_LEFT]) + pad_x - 1)
        gy = max(0, int(g_stats[lbl, cv2.CC_STAT_TOP]) + pad_y - 1)
        gw = max(1, int(g_stats[lbl, cv2.CC_STAT_WIDTH]) - 2 * pad_x + 2)
        gh = max(1, int(g_stats[lbl, cv2.CC_STAT_HEIGHT]) - 2 * pad_y + 2)
        if gx + gw > img_w:
            gw = img_w - gx
        if gy + gh > img_h:
            gh = img_h - gy
        if not (min_icon <= gw <= max_icon and min_icon <= gh <= max_icon):
            continue
        aspect = gw / max(float(gh), 1.0)
        if not (0.28 <= aspect <= 2.2):
            continue

        # Must contain multiple stroke pixels (avoid random 1-dot noise)
        sub_mask = small_mask[gy : gy + gh, gx : gx + gw]
        if float(np.mean(sub_mask > 0)) < 0.08:
            continue

        cand = BoundingBox(x=float(gx), y=float(gy), width=float(gw), height=float(gh))
        # Skip if already represented by an existing icon/small box
        overlaps_existing = False
        for eb in existing_boxes:
            if eb.width > max_icon * 1.6 and eb.height > max_icon * 1.6:
                continue
            ix1, iy1 = max(cand.x, eb.x), max(cand.y, eb.y)
            ix2, iy2 = min(cand.x2, eb.x2), min(cand.y2, eb.y2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                if inter / max(min(cand.area, eb.area), 1.0) >= 0.40:
                    overlaps_existing = True
                    break
        if overlaps_existing:
            continue

        micro_icons.append(
            DetectedElement(
                id=f"micon-{idx}",
                kind="ICON",
                bounds=cand,
                confidence=0.82,
            )
        )
        idx += 1

    return micro_icons


def _extract_donut_charts(
    arr: np.ndarray,
    dpi_scale: float,
) -> list[DetectedElement]:
    """
    Detect multi-color circular donut/ring charts (hollow center surrounded by
    high-chroma annular arcs) directly from chroma connected components so they
    are reconstructed as editable native SVG arc charts instead of broken boxes.
    """
    import cv2  # type: ignore[import-not-found]
    from vision_pipeline.vectorizer import is_donut_chart_patch

    img_h, img_w = arr.shape[:2]
    farr = arr.astype(np.float32)
    chroma = np.max(farr, axis=2) - np.min(farr, axis=2)
    mask = np.where(chroma >= 32.0, 255, 0).astype(np.uint8)

    k_size = max(9, int(round(12 * dpi_scale)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(closed)
    min_dim = max(64, int(round(76 * dpi_scale)))
    max_dim = int(min(img_w, img_h) * 0.72)

    donuts: list[DetectedElement] = []
    idx = 0
    for lbl in range(1, n_lbl):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if not (min_dim <= bw <= max_dim and min_dim <= bh <= max_dim):
            continue
        aspect = float(bw) / max(float(bh), 1.0)
        if not (0.82 <= aspect <= 1.22):
            continue

        pad = max(4, int(round(4 * dpi_scale)))
        px1 = max(0, x - pad)
        py1 = max(0, y - pad)
        px2 = min(img_w, x + bw + pad)
        py2 = min(img_h, y + bh + pad)
        patch = arr[py1:py2, px1:px2]
        # Sample card background from the 4 corners of the donut bounding box
        corners = np.array(
            [patch[0, 0], patch[0, -1], patch[-1, 0], patch[-1, -1]], dtype=np.float32
        )
        bg_med = np.median(corners, axis=0)
        bg_rgb = (int(round(bg_med[0])), int(round(bg_med[1])), int(round(bg_med[2])))
        if not is_donut_chart_patch(patch, bg_rgb):
            continue

        donuts.append(
            DetectedElement(
                id=f"donut-{idx}",
                kind="CHART",
                bounds=BoundingBox(
                    x=float(px1),
                    y=float(py1),
                    width=float(px2 - px1),
                    height=float(py2 - py1),
                ),
                confidence=0.95,
            )
        )
        idx += 1

    return donuts


def _extract_candlestick_charts(
    arr: np.ndarray,
    dpi_scale: float,
    existing_elements: list[DetectedElement],
) -> list[DetectedElement]:
    """
    Detect OHLC candlestick plot regions (repeating green/red candle bodies +
    wicks + volume bars) inside large cards and crop tightly to the active plot
    band (above timeframe selector buttons) so the candlestick chart compiles
    to a single crisp editable SVG instead of shredded IMAGE blocks.
    """
    from vision_pipeline.vectorizer import is_candlestick_chart_patch

    img_h, img_w = arr.shape[:2]
    min_w = int(round(200 * dpi_scale))
    min_h = int(round(130 * dpi_scale))

    # Candidate host cards sorted smallest-first so we pick the tightest chart card.
    # Reject tall full-phone/page containers (height > 55% of canvas or portrait aspect < 1.05).
    candidates = sorted(
        [
            el.bounds
            for el in existing_elements
            if el.kind == "CONTAINER"
            and el.bounds.width >= min_w
            and el.bounds.height >= min_h
            and el.bounds.height <= float(img_h) * 0.55
            and (el.bounds.width / max(el.bounds.height, 1.0)) >= 1.05
            and el.bounds.area < float(img_w * img_h) * 0.55
        ],
        key=lambda b: b.area,
    )
    if not candidates:
        candidates = [
            BoundingBox(x=0.0, y=0.0, width=float(img_w), height=float(img_h))
        ]

    charts: list[DetectedElement] = []
    idx = 0
    for box in candidates:
        # Skip if already covers an extracted candlestick chart
        if any(
            ch.bounds.x >= box.x - 4
            and ch.bounds.x2 <= box.x2 + 4
            and ch.bounds.y >= box.y - 4
            and ch.bounds.y2 <= box.y2 + 4
            for ch in charts
        ):
            continue
        x1 = max(0, int(round(box.x)))
        y1 = max(0, int(round(box.y)))
        x2 = min(img_w, int(round(box.x2)))
        y2 = min(img_h, int(round(box.y2)))
        patch = arr[y1:y2, x1:x2]
        if patch.shape[0] < min_h or patch.shape[1] < min_w:
            continue
        inner = patch[6:-6, 6:-6] if patch.shape[0] > 16 and patch.shape[1] > 16 else patch
        med = np.median(inner.reshape(-1, 3), axis=0)
        bg_rgb = (int(round(med[0])), int(round(med[1])), int(round(med[2])))
        if not is_candlestick_chart_patch(patch, bg_rgb, dpi_scale=dpi_scale):
            continue

        # Trim tight around the active green/red candle + volume vertical band
        # so timeframe selector tabs below the chart stay independent buttons.
        rgb = patch.astype(np.float32)
        bg_arr = np.array(bg_rgb, dtype=np.float32)
        dist = np.linalg.norm(rgb - bg_arr, axis=2)
        r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        active = (
            ((g_ch > r_ch + 16.0) & (g_ch > b_ch + 6.0))
            | ((r_ch > g_ch + 18.0) & (r_ch > b_ch + 8.0))
        ) & (dist >= 16.0)
        ys, xs = np.nonzero(active)
        if ys.size < 40:
            continue
        pad_y = max(12, int(round(14 * dpi_scale)))
        pad_x = max(8, int(round(10 * dpi_scale)))
        cy1 = max(y1 + 4, y1 + int(ys.min()) - pad_y)
        cy2 = min(y2 - 4, y1 + int(ys.max()) + max(6, int(round(6 * dpi_scale))))
        cx1 = max(x1 + 4, x1 + int(xs.min()) - pad_x)
        cx2 = min(x2 - 4, x1 + int(xs.max()) + pad_x)
        if (cx2 - cx1) < min_w * 0.7 or (cy2 - cy1) < min_h * 0.6:
            continue

        charts.append(
            DetectedElement(
                id=f"candle-{idx}",
                kind="CHART",
                bounds=BoundingBox(
                    x=float(cx1),
                    y=float(cy1),
                    width=float(cx2 - cx1),
                    height=float(cy2 - cy1),
                ),
                confidence=0.95,
            )
        )
        idx += 1

    return charts


def _extract_timeline_connectors(
    arr: np.ndarray,
    dpi_scale: float,
    existing_elements: list[DetectedElement],
) -> list[DetectedElement]:
    """
    Detect vertical glowing step/flowchart connectors (e.g. purple ●—|—● stems
    bridging stacked IF -> THEN -> LIMIT rule cards) from saturated narrow
    vertical chroma components sitting in the gap between sibling cards.
    """
    import cv2  # type: ignore[import-not-found]

    img_h, img_w = arr.shape[:2]
    farr = arr.astype(np.float32)
    chroma = np.max(farr, axis=2) - np.min(farr, axis=2)
    mask = np.where(chroma >= 38.0, 255, 0).astype(np.uint8)

    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(5, int(round(7 * dpi_scale)))))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_v)

    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(closed)
    min_h = max(36, int(round(32 * dpi_scale)))
    max_h = max(180, int(round(110 * dpi_scale)))
    max_w = max(44, int(round(36 * dpi_scale)))
    min_w = max(8, int(round(8 * dpi_scale)))

    # Stacked host cards that connectors can bridge between, and chart regions to ignore
    cards = [
        el.bounds
        for el in existing_elements
        if el.kind == "CONTAINER"
        and el.bounds.width >= 160.0 * dpi_scale
        and el.bounds.height >= 40.0 * dpi_scale
    ]
    chart_boxes = [
        el.bounds
        for el in existing_elements
        if el.id.startswith(("candle-", "donut-"))
    ]

    connectors: list[DetectedElement] = []
    idx = 0
    for lbl in range(1, n_lbl):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        if (bw / max(float(bh), 1.0)) > 0.68:
            continue

        cx = x + bw / 2.0
        cy = y + bh / 2.0
        if any(cb.x <= cx <= cb.x2 and cb.y <= cy <= cb.y2 for cb in chart_boxes):
            continue

        # Intrinsic dumbbell (●—|—●) shape check: continuous narrow vertical stem
        # centered between wider symmetric circular bulbs at top and bottom.
        sub = labels[y : y + bh, x : x + bw] == lbl
        row_w = np.sum(sub, axis=1).astype(np.float32)
        t_end = max(2, int(bh * 0.28))
        b_start = min(bh - 2, int(bh * 0.72))
        m_start = max(t_end, int(bh * 0.34))
        m_end = min(b_start, int(bh * 0.66))
        is_dumbbell = False
        if m_end > m_start:
            top_w = float(np.max(row_w[:t_end]))
            bot_w = float(np.max(row_w[b_start:]))
            mid_w = float(np.median(row_w[m_start:m_end]))
            mid_nonzero = float(np.mean(row_w[m_start:m_end] > 0))
            if (
                mid_nonzero >= 0.85
                and 1.0 <= mid_w <= max(10.0 * dpi_scale, bw * 0.45)
                and top_w >= mid_w * 1.75
                and bot_w >= mid_w * 1.75
                and max(top_w, bot_w) <= max(1.0, min(top_w, bot_w)) * 1.65
            ):
                t_xs = np.nonzero(sub[:t_end])[1]
                m_xs = np.nonzero(sub[m_start:m_end])[1]
                b_xs = np.nonzero(sub[b_start:])[1]
                if t_xs.size and m_xs.size and b_xs.size:
                    tx = float(np.mean(t_xs))
                    mx = float(np.mean(m_xs))
                    bx_c = float(np.mean(b_xs))
                    max_shift = max(abs(tx - mx), abs(bx_c - mx), abs(tx - bx_c))
                    if max_shift <= max(3.5, bw * 0.22):
                        is_dumbbell = True

        # Fallback: bridges between an upper card and a distinct lower card
        bridges_two = False
        if not is_dumbbell and len(cards) >= 2:
            upper_cards = [
                cb
                for cb in cards
                if cb.x <= cx <= cb.x2
                and (y - 16.0 * dpi_scale) <= cb.y2 <= (y + bh * 0.55)
            ]
            lower_cards = [
                cb
                for cb in cards
                if cb.x <= cx <= cb.x2
                and (y + bh * 0.45) <= cb.y <= (y + bh + 16.0 * dpi_scale)
            ]
            bridges_two = any(
                lc.y >= uc.y2 - 4.0 for uc in upper_cards for lc in lower_cards
            )

        if not (is_dumbbell or bridges_two):
            continue

        pad = max(4, int(round(4 * dpi_scale)))
        px1 = max(0, x - pad)
        py1 = max(0, y - pad)
        px2 = min(img_w, x + bw + pad)
        py2 = min(img_h, y + bh + pad)
        connectors.append(
            DetectedElement(
                id=f"conn-{idx}",
                kind="ICON",
                bounds=BoundingBox(
                    x=float(px1),
                    y=float(py1),
                    width=float(px2 - px1),
                    height=float(py2 - py1),
                ),
                confidence=0.93,
            )
        )
        idx += 1

    return connectors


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

    def detect(
        self,
        image: Image.Image,
        ocr_regions: Sequence[OCRRegion] = (),
    ) -> list[DetectedElement]:
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        img_h, img_w, _ = arr.shape
        canvas_area = float(img_w * img_h)
        dpi_scale = _estimate_dpi_scale(img_w, img_h)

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

        try:
            raw_boxes = _extract_boxes_opencv(arr)
        except ImportError:
            raw_boxes = _extract_boxes_numpy(arr)

        refined_boxes: list[tuple[int, int, int, int]] = []
        seen_boxes: set[tuple[int, int, int, int]] = set()
        for x, y, w, h in sorted(
            raw_boxes, key=lambda b: (b[1], b[0], -b[2] * b[3])
        ):
            if w < self.min_width or h < self.min_height:
                continue
            if (w * h) / max(canvas_area, 1.0) >= self.max_canvas_coverage:
                continue

            x, y, w, h = _trim_canvas_bleed(arr, x, y, w, h, canvas_bg_rgb)
            x, y, w, h = _refine_card_bounds(arr, x, y, w, h)
            x, y, w, h = _snap_card_to_outer_border(arr, x, y, w, h, dpi_scale=dpi_scale)
            if w < self.min_width or h < self.min_height:
                continue

            key = (x, y, w, h)
            if key in seen_boxes:
                continue
            seen_boxes.add(key)
            refined_boxes.append(key)

        # Detect 2D grid tessellations BEFORE semantic classification so empty
        # calendar/table grid cells are forced to CONTAINER instead of BUTTON/INPUT.
        grid_indices = _mark_grid_cells(refined_boxes)
        icon_max_dim = 48.0 * dpi_scale
        ocr_boxes = [reg.bounds for reg in ocr_regions]

        elements: list[DetectedElement] = []
        for idx, (x, y, w, h) in enumerate(refined_boxes):
            patch = arr[y : y + h, x : x + w]
            in_mobile_status_bar = img_h > img_w * 1.4 and y < int(img_h * 0.055)

            if idx in grid_indices:
                kind: ElementKind = "CONTAINER"
            else:
                ext_med = _sample_exterior_ring_median(arr, x, y, w, h)
                inner_p = (
                    patch[2:-2, 2:-2]
                    if (h > 6 and w > 6)
                    else patch
                )
                inner_med = np.median(
                    inner_p.reshape(-1, 3).astype(np.float32), axis=0
                )
                has_contrasting_fill = (
                    ext_med is not None
                    and float(np.linalg.norm(inner_med - ext_med)) >= 18.0
                )
                has_ocr_child = any(
                    x < (ob.x + ob.width * 0.5) < (x + w)
                    and y < (ob.y + ob.height * 0.5) < (y + h)
                    for ob in ocr_boxes
                )
                has_icon_child = any(
                    oi != idx
                    and ow <= icon_max_dim
                    and oh <= icon_max_dim
                    and ox >= x
                    and oy >= y
                    and (ox + ow) <= (x + w)
                    and (oy + oh) <= (y + h)
                    for oi, (ox, oy, ow, oh) in enumerate(refined_boxes)
                )
                kind = _classify_box(
                    float(w),
                    float(h),
                    canvas_area,
                    patch,
                    dpi_scale=dpi_scale,
                    x=float(x),
                    y=float(y),
                    img_w=img_w,
                    img_h=img_h,
                    has_contrasting_fill=has_contrasting_fill,
                    has_ocr_or_icon_child=(has_ocr_child or has_icon_child),
                )
                # Small wide arcs in the mobile status bar (e.g. 66x21 Wi-Fi top arc)
                # must be classified as ICON, never as solid BUTTON/CONTAINER pills.
                if (
                    in_mobile_status_bar
                    and kind in ("BUTTON", "CONTAINER")
                    and w <= int(round(56 * dpi_scale))
                    and h <= int(round(28 * dpi_scale))
                ):
                    kind = "ICON"
                if kind in ("BUTTON", "CONTAINER") and _is_bordered_input(
                    arr, x, y, w, h, dpi_scale=dpi_scale
                ):
                    kind = "INPUT"

            if kind == "IMAGE" and _is_circular_avatar(arr, x, y, w, h):
                radius = float(min(w, h)) / 2.0
            else:
                radius = _estimate_corner_radius(arr, x, y, w, h, dpi_scale=dpi_scale)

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

        # Merge dedicated 1px divider lines, filled primitives (progress bars,
        # status pills, bordered inputs), grouped micro-icons, and parametric
        # donut / candlestick chart regions when OpenCV is available.
        container_boxes = [el.bounds for el in elements if el.kind == "CONTAINER"]
        try:
            primitives = _extract_filled_primitives(arr, canvas_bg_rgb, dpi_scale=dpi_scale)
            dividers = _extract_divider_lines(
                arr, container_boxes=container_boxes, ocr_boxes=ocr_boxes
            )
            micro_icons = _extract_grouped_micro_icons(
                arr, dpi_scale, [el.bounds for el in elements]
            )
            donut_charts = _extract_donut_charts(arr, dpi_scale)
            candlestick_charts = _extract_candlestick_charts(arr, dpi_scale, elements)
            connectors = _extract_timeline_connectors(
                arr, dpi_scale, elements + donut_charts + candlestick_charts
            )
        except ImportError:
            primitives = []
            dividers = []
            micro_icons = []
            donut_charts = []
            candlestick_charts = []
            connectors = []

        # Force any primitive belonging to a 2D grid tessellation to CONTAINER
        if primitives:
            combined_tuples = list(refined_boxes) + [
                (
                    int(round(p.bounds.x)),
                    int(round(p.bounds.y)),
                    int(round(p.bounds.width)),
                    int(round(p.bounds.height)),
                )
                for p in primitives
            ]
            combined_grid = _mark_grid_cells(combined_tuples)
            base_len = len(refined_boxes)
            for p_idx, prim in enumerate(primitives):
                if (base_len + p_idx) in combined_grid and prim.kind in ("BUTTON", "INPUT"):
                    prim.kind = "CONTAINER"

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

        for mi in micro_icons:
            elements.append(mi)
            existing_boxes.append(mi.bounds)

        for dc in donut_charts:
            elements.append(dc)
            existing_boxes.append(dc.bounds)

        for cc in candlestick_charts:
            elements.append(cc)
            existing_boxes.append(cc.bounds)

        if connectors:
            # Drop small partial ICON fragments (e.g. a connector's top bulb)
            # that are already covered by a full timeline connector.
            cleaned_elems: list[DetectedElement] = []
            for el in elements:
                if el.kind == "ICON" and not el.id.startswith("conn-"):
                    covered_by_conn = False
                    for conn in connectors:
                        ix1 = max(el.bounds.x, conn.bounds.x)
                        iy1 = max(el.bounds.y, conn.bounds.y)
                        ix2 = min(el.bounds.x2, conn.bounds.x2)
                        iy2 = min(el.bounds.y2, conn.bounds.y2)
                        if ix2 > ix1 and iy2 > iy1:
                            inter = (ix2 - ix1) * (iy2 - iy1)
                            if inter / max(el.bounds.area, 1.0) >= 0.45:
                                covered_by_conn = True
                                break
                    if covered_by_conn:
                        continue
                cleaned_elems.append(el)
            elements = cleaned_elems
            for conn in connectors:
                elements.append(conn)
                existing_boxes.append(conn.bounds)

        # Partition multi-surface layouts (e.g. desktop sidebar + main content
        # background pane, or mobile elevated bottom action bar) and suppress
        # giant false contour boxes that illegally bridge across a sidebar seam.
        surface_panes, sidebar_x = _extract_surface_panes(
            arr, dividers, canvas_bg_rgb, dpi_scale=dpi_scale
        )
        if sidebar_x is not None:
            elements = [
                el
                for el in elements
                if not (
                    el.kind == "CONTAINER"
                    and el.bounds.x < sidebar_x - 20.0
                    and el.bounds.x2 > sidebar_x + 80.0
                    and el.bounds.height >= img_h * 0.45
                )
            ]
        for pane in surface_panes:
            # Skip if an identical-bounds container already exists
            if not any(
                abs(el.bounds.x - pane.bounds.x) <= 12.0
                and abs(el.bounds.y - pane.bounds.y) <= 12.0
                and abs(el.bounds.width - pane.bounds.width) <= 24.0
                and abs(el.bounds.height - pane.bounds.height) <= 24.0
                for el in elements
            ):
                elements.insert(0, pane)
                existing_boxes.append(pane.bounds)

        # Keep divider lines that are not redundant perimeter borders of detected boxes
        div_tol = max(4.0, round(4.5 * dpi_scale, 1))
        for div in dividers:
            if not _divider_on_box_perimeter(div.bounds, existing_boxes, tol=div_tol):
                elements.append(div)

        return elements


class OmniParserDetector(ElementDetector):
    """
    CPU-fast YOLO/OmniParser UI element detector.
    Supports lightweight pure-ONNX inference via `onnxruntime` (no PyTorch
    required) when `VISION_MODEL_PATH` ends in `.onnx`, or `ultralytics.YOLO`
    for `.pt` weights. Falls back to OpenCVContourDetector when absent.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        fallback_to_opencv: bool = True,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        merge_with_opencv: bool = True,
    ) -> None:
        self.model_path = model_path or os.environ.get("VISION_MODEL_PATH")
        self.fallback_to_opencv = fallback_to_opencv
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.merge_with_opencv = merge_with_opencv
        self._model = None
        self._onnx_session = None
        self._fallback = OpenCVContourDetector()

    def _load_onnx_session(self):
        if self._onnx_session is not None:
            return self._onnx_session
        import onnxruntime as ort  # type: ignore[import-not-found]

        self._onnx_session = ort.InferenceSession(
            self.model_path,
            providers=["CPUExecutionProvider"],
        )
        return self._onnx_session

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

    def _detect_onnx(self, image: Image.Image) -> list[DetectedElement]:
        import cv2  # type: ignore[import-not-found]

        session = self._load_onnx_session()
        inp = session.get_inputs()[0]
        inp_shape = inp.shape
        net_h = int(inp_shape[2]) if isinstance(inp_shape[2], int) else 640
        net_w = int(inp_shape[3]) if isinstance(inp_shape[3], int) else 640

        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        img_h, img_w = arr.shape[:2]
        canvas_area = float(img_w * img_h)
        dpi_scale = _estimate_dpi_scale(img_w, img_h)

        # Letterbox resize preserving aspect ratio
        scale = min(net_w / float(img_w), net_h / float(img_h))
        rw = max(1, int(round(img_w * scale)))
        rh = max(1, int(round(img_h * scale)))
        resized = cv2.resize(arr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        pad_x = (net_w - rw) // 2
        pad_y = (net_h - rh) // 2
        canvas = np.full((net_h, net_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + rh, pad_x : pad_x + rw] = resized

        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        outputs = session.run(None, {inp.name: blob})
        raw = np.asarray(outputs[0])
        if raw.ndim == 3:
            raw = raw[0]
        # YOLOv8 ONNX exports (4+nc, N); transpose to (N, 4+nc) if needed
        if raw.shape[0] < raw.shape[1] and raw.shape[0] <= 128:
            raw = raw.T

        boxes_xyxy: list[list[float]] = []
        scores: list[float] = []
        for row in raw:
            if row.shape[0] < 5:
                continue
            cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            conf = float(np.max(row[4:]))
            if conf < self.conf_threshold:
                continue
            x1 = max(0.0, min(float(img_w), (cx - bw / 2.0 - pad_x) / scale))
            y1 = max(0.0, min(float(img_h), (cy - bh / 2.0 - pad_y) / scale))
            x2 = max(0.0, min(float(img_w), (cx + bw / 2.0 - pad_x) / scale))
            y2 = max(0.0, min(float(img_h), (cy + bh / 2.0 - pad_y) / scale))
            if (x2 - x1) < 6.0 or (y2 - y1) < 6.0:
                continue
            boxes_xyxy.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(conf)

        if not boxes_xyxy:
            return []

        keep_idxs = cv2.dnn.NMSBoxes(
            boxes_xyxy, scores, self.conf_threshold, self.iou_threshold
        )
        elements: list[DetectedElement] = []
        if len(keep_idxs) == 0:
            return elements
        for out_i, idx in enumerate(np.asarray(keep_idxs).reshape(-1).tolist()):
            bx, by, bw, bh = boxes_xyxy[idx]
            ix, iy = int(round(bx)), int(round(by))
            iw, ih = max(1, int(round(bw))), max(1, int(round(bh)))
            patch = arr[iy : min(img_h, iy + ih), ix : min(img_w, ix + iw)]
            ext_med = _sample_exterior_ring_median(arr, ix, iy, iw, ih)
            inner_p = patch[2:-2, 2:-2] if (ih > 6 and iw > 6) else patch
            inner_med = (
                np.median(inner_p.reshape(-1, 3).astype(np.float32), axis=0)
                if inner_p.size > 0
                else np.zeros(3, dtype=np.float32)
            )
            has_contrasting_fill = (
                ext_med is not None
                and float(np.linalg.norm(inner_med - ext_med)) >= 18.0
            )
            kind = _classify_box(
                float(iw),
                float(ih),
                canvas_area,
                patch,
                dpi_scale=dpi_scale,
                x=float(ix),
                y=float(iy),
                img_w=img_w,
                img_h=img_h,
                has_contrasting_fill=has_contrasting_fill,
            )
            if kind in ("BUTTON", "CONTAINER") and _is_bordered_input(arr, ix, iy, iw, ih, dpi_scale=dpi_scale):
                kind = "INPUT"
            radius = (
                float(min(iw, ih)) / 2.0
                if (kind == "IMAGE" and _is_circular_avatar(arr, ix, iy, iw, ih))
                else _estimate_corner_radius(arr, ix, iy, iw, ih, dpi_scale=dpi_scale)
            )
            elements.append(
                DetectedElement(
                    id=f"omni-{out_i}",
                    kind=kind,
                    bounds=BoundingBox(x=bx, y=by, width=bw, height=bh),
                    confidence=min(1.0, max(0.0, scores[idx])),
                    corner_radius=radius if radius > 0 else None,
                )
            )
        return elements

    def detect(self, image: Image.Image) -> list[DetectedElement]:
        if not self.model_path or not os.path.exists(self.model_path):
            if self.fallback_to_opencv:
                return self._fallback.detect(image)
            raise RuntimeError(
                "VISION_MODEL_PATH is not configured for OmniParserDetector."
            )

        if self.model_path.lower().endswith(".onnx"):
            onnx_elements = self._detect_onnx(image)
            if not self.merge_with_opencv:
                return onnx_elements
            cv_elements = self._fallback.detect(image)
            return [*onnx_elements, *cv_elements]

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
