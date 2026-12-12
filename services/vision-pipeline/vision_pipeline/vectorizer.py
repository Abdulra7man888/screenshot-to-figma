from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import cv2  # type: ignore[import-not-found]
import numpy as np

from vision_pipeline.color_sampler import rgb_to_hex


def _format_coord(val: float) -> str:
    rounded = round(float(val), 1)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.1f}"


def vectorize_icon(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> Optional[tuple[str, str]]:
    """
    Convert a cropped icon RGB patch into an editable SVG string and median
    foreground hex color using contour extraction and polygon simplification.

    Returns `(svg_markup, foreground_hex)` or `None` if no foreground contours
    can be extracted.
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return None
    h, w = patch.shape[:2]
    if h < 4 or w < 4:
        return None

    rgb = patch[:, :, :3].astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)
    dist = np.linalg.norm(rgb - bg, axis=2)

    mask = (dist >= 28.0).astype(np.uint8) * 255
    if int(np.count_nonzero(mask)) < 4:
        # Fallback: adaptive Otsu threshold on luminance delta
        lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        bg_lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
        delta = np.clip(np.abs(lum - bg_lum), 0.0, 255.0).astype(np.uint8)
        if int(delta.max()) < 12:
            return None
        _, mask = cv2.threshold(delta, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if int(np.count_nonzero(mask)) < 4:
            return None

    fg_pixels = rgb[mask > 0]
    med_rgb = np.median(fg_pixels, axis=0)
    fg_hex = rgb_to_hex(int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]))

    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    subpaths: list[str] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        peri = cv2.arcLength(contour, True)
        if peri <= 0.0:
            continue
        eps = min(1.8, max(0.75, 0.004 * peri))
        approx = cv2.approxPolyDP(contour, eps, True)
        if len(approx) < 3:
            approx = contour
        pts = approx.reshape(-1, 2)
        cmds = [f"M {_format_coord(pts[0][0])} {_format_coord(pts[0][1])}"]
        for px, py in pts[1:]:
            cmds.append(f"L {_format_coord(px)} {_format_coord(py)}")
        cmds.append("Z")
        subpaths.append(" ".join(cmds))

    if not subpaths:
        return None

    d_attr = " ".join(subpaths)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
        f'<path d="{d_attr}" fill="{fg_hex}" fill-rule="evenodd"/>'
        f"</svg>"
    )
    return svg, fg_hex


def _detect_horizontal_gridlines(
    inner: np.ndarray,
    dist: np.ndarray,
    chroma: np.ndarray,
    bg_chroma: float,
    ox: int,
    oy: int,
    curve_mask: Optional[np.ndarray] = None,
) -> list[tuple[float, str, bool]]:
    """
    Detect solid or dashed horizontal gridlines spanning across the chart
    interior — even where a gridline crosses a translucent gradient area fill —
    by checking local vertical contrast against rows ±3px above and below.
    Returns `(y_coord, hex_color, is_dashed)` tuples.
    """
    inner_h, inner_w = inner.shape[:2]
    if inner_h < 10 or inner_w < 24:
        return []

    non_curve = (
        ~curve_mask
        if curve_mask is not None
        else np.ones((inner_h, inner_w), dtype=bool)
    )

    # Local vertical ridge test works over both flat backgrounds and smooth
    # vertical gradient area fills (where row[r] ≈ average of r-step and r+step).
    # Scale ridge offset by chart height so 4-5px retina dashed lines are caught.
    step = max(3, min(7, int(round(inner_h / 75.0))))
    if inner_h <= step * 2 + 2:
        step = 3
    ridge = np.zeros((inner_h, inner_w), dtype=bool)
    diff_up = np.linalg.norm(inner[step:-step] - inner[: -2 * step], axis=2)
    diff_dn = np.linalg.norm(inner[step:-step] - inner[2 * step :], axis=2)
    ridge[step:-step] = (diff_up >= 7.0) & (diff_dn >= 7.0) & non_curve[step:-step]

    # Also keep flat-background subtle test for 1px lines near top/bottom edges
    subtle = (
        (dist >= 6.0)
        & (dist <= 48.0)
        & (np.abs(chroma - bg_chroma) <= 16.0)
        & non_curve
    )
    grid_px = ridge | subtle

    row_cov = np.mean(grid_px, axis=1)
    candidate_rows = np.nonzero(row_cov >= 0.22)[0]
    grid_rows_list: list[int] = []
    for r in candidate_rows.tolist():
        xs = np.nonzero(grid_px[r])[0]
        if (
            xs.size >= 6
            and int(xs[0]) <= int(inner_w * 0.25)
            and int(xs[-1]) >= int(inner_w * 0.75)
        ):
            grid_rows_list.append(r)
    if not grid_rows_list:
        return []

    # Group contiguous rows into single gridline bands (1-7px thick on retina)
    max_band_thick = max(4, step + 1)
    bands: list[list[int]] = []
    for r in grid_rows_list:
        if not bands or r > bands[-1][-1] + 2:
            bands.append([r])
        else:
            bands[-1].append(r)

    lines: list[tuple[float, str, bool]] = []
    for band in bands:
        if len(band) > max_band_thick:
            continue
        y_center = float(np.mean(band)) + float(oy)
        band_mask = grid_px[band, :]
        band_pixels = inner[band, :, :][band_mask]
        if band_pixels.size == 0:
            continue
        med = np.median(band_pixels, axis=0)
        on_1d = np.any(band_mask, axis=0).astype(np.int8)
        transitions = int(np.count_nonzero(np.diff(on_1d) == 1))
        is_dashed = transitions >= 5 and float(np.mean(on_1d)) < 0.82
        lines.append(
            (y_center, rgb_to_hex(int(med[0]), int(med[1]), int(med[2])), is_dashed)
        )
        if len(lines) >= 6:
            break

    return lines


def _detect_vertical_dashed_lines(
    inner: np.ndarray,
    ox: int,
    oy: int,
    curve_mask: Optional[np.ndarray] = None,
) -> list[tuple[float, float, float, str]]:
    """
    Detect vertical dashed drop-lines (e.g. tooltip crosshair drop-line down to
    a timestamp label) via local horizontal ridge contrast against cols ±3px.
    Returns `(x_coord, y_start, y_end, hex_color)` tuples.
    """
    inner_h, inner_w = inner.shape[:2]
    if inner_h < 32 or inner_w < 24:
        return []

    non_curve = (
        ~curve_mask
        if curve_mask is not None
        else np.ones((inner_h, inner_w), dtype=bool)
    )
    step = max(3, min(7, int(round(inner_w / 180.0))))
    if inner_w <= step * 2 + 2:
        step = 3
    ridge = np.zeros((inner_h, inner_w), dtype=bool)
    diff_l = np.linalg.norm(inner[:, step:-step] - inner[:, : -2 * step], axis=2)
    diff_r = np.linalg.norm(inner[:, step:-step] - inner[:, 2 * step :], axis=2)
    ridge[:, step:-step] = (diff_l >= 7.0) & (diff_r >= 7.0) & non_curve[:, step:-step]

    col_cov = np.mean(ridge, axis=0)
    cand_cols = np.nonzero(col_cov >= 0.18)[0]
    if cand_cols.size == 0:
        return []

    max_band_thick = max(4, step + 1)
    bands: list[list[int]] = []
    for c in cand_cols.tolist():
        if not bands or c > bands[-1][-1] + 2:
            bands.append([c])
        else:
            bands[-1].append(c)

    vlines: list[tuple[float, float, float, str]] = []
    for band in bands:
        if len(band) > max_band_thick:
            continue
        band_mask = ridge[:, band]
        on_1d = np.any(band_mask, axis=1).astype(np.int8)
        ys = np.nonzero(on_1d)[0]
        if ys.size < 8:
            continue
        y_span = int(ys[-1]) - int(ys[0])
        transitions = int(np.count_nonzero(np.diff(on_1d) == 1))
        if y_span < int(inner_h * 0.35) or transitions < 4 or float(np.mean(on_1d)) >= 0.82:
            continue
        band_pixels = inner[:, band, :][band_mask]
        if band_pixels.size == 0:
            continue
        med = np.median(band_pixels, axis=0)
        vlines.append(
            (
                float(np.mean(band)) + float(ox),
                float(int(ys[0]) + oy),
                float(int(ys[-1]) + oy),
                rgb_to_hex(int(med[0]), int(med[1]), int(med[2])),
            )
        )
        if len(vlines) >= 2:
            break

    return vlines


def vectorize_chart(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
    mask_boxes: Sequence[tuple[int, int, int, int]] = (),
) -> Optional[str]:
    """
    Convert a cropped dark-mode or light-mode line/area chart RGB patch into
    clean, editable SVG markup containing optional gridlines, optional gradient
    area fill, and an editable `<path>` stroke for the main curve.
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return None
    h, w = patch.shape[:2]
    if w < 48 or h < 32:
        return None

    working = patch[:, :, :3].copy()
    if mask_boxes:
        bg_u8 = np.array(bg_rgb, dtype=np.uint8)
        for mx1, my1, mx2, my2 in mask_boxes:
            cx1 = max(0, min(w, int(mx1)))
            cy1 = max(0, min(h, int(my1)))
            cx2 = max(0, min(w, int(mx2)))
            cy2 = max(0, min(h, int(my2)))
            if cx2 > cx1 and cy2 > cy1:
                working[cy1:cy2, cx1:cx2] = bg_u8

    pad = 4 if (h >= 40 and w >= 56) else 2
    inner = working[pad:-pad, pad:-pad, :3].astype(np.float32)
    inner_h, inner_w = inner.shape[:2]
    if inner_h < 16 or inner_w < 32:
        return None

    bg = np.array(bg_rgb, dtype=np.float32)
    dist = np.linalg.norm(inner - bg, axis=2)
    chroma = np.max(inner, axis=2) - np.min(inner, axis=2)

    # Prefer saturated accent pixels for the main curve; fall back to high-contrast
    # foreground pixels for monochrome line charts.
    accent_mask = (chroma >= 24.0) & (dist >= 16.0)
    if int(np.count_nonzero(accent_mask)) < 20:
        accent_mask = dist >= 28.0
    if int(np.count_nonzero(accent_mask)) < 16:
        return None

    # Isolate the highest-contrast/most-saturated cluster (top 5%) as the curve
    # stroke color, cleanly separating a thin 2-4px stroke from a much larger
    # translucent area fill underneath.
    scores = dist + 0.75 * chroma
    cand_pixels = inner[accent_mask]
    cand_scores = scores[accent_mask]
    cutoff = float(np.percentile(cand_scores, 95))
    top_pixels = cand_pixels[cand_scores >= cutoff]
    accent_rgb = np.median(top_pixels, axis=0)
    accent_hex = rgb_to_hex(int(accent_rgb[0]), int(accent_rgb[1]), int(accent_rgb[2]))
    accent_dist = float(np.linalg.norm(accent_rgb - bg))

    # Build a mask focused on the main curve stroke
    stroke_tol = min(60.0, max(32.0, accent_dist * 0.35))
    curve_mask = (
        accent_mask
        & (np.linalg.norm(inner - accent_rgb, axis=2) <= stroke_tol)
    )
    if int(np.count_nonzero(curve_mask)) < 12:
        curve_mask = accent_mask

    # Trace topmost curve pixel y_top(x) sampled every 2-4px
    step = max(2, min(4, inner_w // 48))
    raw_pts: list[tuple[float, float]] = []
    for cx in range(0, inner_w, step):
        ys = np.nonzero(curve_mask[:, cx])[0]
        if ys.size > 0:
            raw_pts.append((float(cx + pad), float(ys[0] + pad)))

    if len(raw_pts) < 4:
        return None

    x_span = raw_pts[-1][0] - raw_pts[0][0]
    if x_span < float(inner_w) * 0.30:
        return None

    # Simplify curve polyline with approxPolyDP (epsilon ~2.0px)
    pts_np = np.array(raw_pts, dtype=np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(pts_np, 2.0, False).reshape(-1, 2)
    if len(approx) < 2:
        approx = np.array(raw_pts, dtype=np.float32)

    line_cmds = [f"M {_format_coord(approx[0][0])} {_format_coord(approx[0][1])}"]
    for px, py in approx[1:]:
        line_cmds.append(f"L {_format_coord(px)} {_format_coord(py)}")
    line_d = " ".join(line_cmds)

    # Detect translucent/gradient area fill underneath y_top(x)
    fill_cols = 0
    fill_y_max = 0.0
    below_offset = 5
    for px, py in raw_pts:
        ix = int(round(px)) - pad
        iy_start = int(round(py)) - pad + below_offset
        if ix < 0 or ix >= inner_w or iy_start >= inner_h - 2:
            continue
        col_dist = dist[iy_start:, ix]
        col_chroma = chroma[iy_start:, ix]
        fill_pixels = (col_dist >= 8.0) & (
            (col_dist < max(accent_dist * 0.90, 30.0)) | (col_chroma >= 12.0)
        )
        if col_dist.size > 0 and float(np.mean(fill_pixels)) >= 0.25:
            fill_cols += 1
            fill_rows = np.nonzero(fill_pixels)[0]
            if fill_rows.size > 0:
                candidate_bottom = float(iy_start + int(fill_rows[-1]) + pad)
                if candidate_bottom > fill_y_max:
                    fill_y_max = candidate_bottom

    has_area_fill = (fill_cols / max(len(raw_pts), 1)) >= 0.30 and fill_y_max > 0.0

    # Detect faint horizontal gridlines (solid or dashed) and vertical dashed
    # drop-lines on full-sized charts (skip compact sparklines which have none).
    bg_chroma = float(np.max(bg) - np.min(bg))
    if w >= 240 and h >= 100:
        gridlines = _detect_horizontal_gridlines(
            inner, dist, chroma, bg_chroma, pad, pad, curve_mask=curve_mask
        )
        vlines = _detect_vertical_dashed_lines(inner, pad, pad, curve_mask=curve_mask)
    else:
        gridlines = []
        vlines = []
    dash_px = max(4, min(12, int(round(w / 110.0))))
    grid_stroke_w = 1.5 if w >= 700 else 1

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
    ]

    if has_area_fill:
        parts.append(
            "<defs>"
            '<linearGradient id="chart-area-grad" x1="0" y1="0" x2="0" y2="1">'
            f'<stop offset="0%" stop-color="{accent_hex}" stop-opacity="0.30"/>'
            f'<stop offset="100%" stop-color="{accent_hex}" stop-opacity="0.02"/>'
            "</linearGradient>"
            "</defs>"
        )

    for gy, ghex, is_dashed in gridlines:
        dash_attr = f' stroke-dasharray="{dash_px} {dash_px}"' if is_dashed else ""
        parts.append(
            f'<line x1="{pad}" y1="{_format_coord(gy)}" x2="{w - pad}" '
            f'y2="{_format_coord(gy)}" stroke="{ghex}" stroke-width="{grid_stroke_w}"'
            f'{dash_attr} opacity="0.6"/>'
        )

    for vx, vy1, vy2, vhex in vlines:
        parts.append(
            f'<line x1="{_format_coord(vx)}" y1="{_format_coord(vy1)}" '
            f'x2="{_format_coord(vx)}" y2="{_format_coord(vy2)}" stroke="{vhex}" '
            f'stroke-width="{grid_stroke_w}" stroke-dasharray="{dash_px} {dash_px}" '
            f'opacity="0.65"/>'
        )

    if has_area_fill:
        y_bottom = min(float(h - pad), fill_y_max)
        area_d = (
            f"{line_d} "
            f"L {_format_coord(approx[-1][0])} {_format_coord(y_bottom)} "
            f"L {_format_coord(approx[0][0])} {_format_coord(y_bottom)} Z"
        )
        parts.append(f'<path d="{area_d}" fill="url(#chart-area-grad)"/>')

    parts.append(
        f'<path fill="none" stroke="{accent_hex}" stroke-width="2.5" '
        f'stroke-linecap="round" stroke-linejoin="round" d="{line_d}"/>'
    )
    parts.append("</svg>")
    return "".join(parts)
