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


def _open_points_to_smooth_svg_path(
    pts: np.ndarray,
    tension: float = 0.22,
) -> str:
    """
    Convert an open polyline (shape `(N, 2)`) into a C1-continuous,
    overshoot-free Fritsch-Carlson Monotone Cubic Hermite SVG Bézier path
    (`M x y C c1x c1y c2x c2y x y ...`) so line charts, sparklines, and
    candlestick EMA curves render as silky-smooth splines with zero kinks.
    """
    n = int(len(pts))
    if n == 0:
        return ""
    if n == 1:
        return f"M {_format_coord(pts[0, 0])} {_format_coord(pts[0, 1])}"
    if n == 2:
        return (
            f"M {_format_coord(pts[0, 0])} {_format_coord(pts[0, 1])} "
            f"L {_format_coord(pts[1, 0])} {_format_coord(pts[1, 1])}"
        )

    xs = pts[:, 0].astype(np.float64)
    ys = pts[:, 1].astype(np.float64)
    dxs = np.diff(xs)
    dys = np.diff(ys)

    # Check if x is strictly monotonic (standard time-series / chart curves)
    if bool(np.all(dxs > 1e-3)):
        slopes = dys / dxs
        tangents = np.zeros(n, dtype=np.float64)
        tangents[0] = slopes[0]
        tangents[-1] = slopes[-1]
        for i in range(1, n - 1):
            m0 = slopes[i - 1]
            m1 = slopes[i]
            if m0 * m1 <= 0.0:
                # Exact horizontal tangent at local peaks and troughs (zero overshoot)
                tangents[i] = 0.0
            else:
                # Weighted harmonic mean (Fritsch-Carlson) handles uneven knot spacing cleanly
                w0 = 2.0 * dxs[i] + dxs[i - 1]
                w1 = dxs[i] + 2.0 * dxs[i - 1]
                tangents[i] = (w0 + w1) / (w0 / m0 + w1 / m1)

        cmds = [f"M {_format_coord(xs[0])} {_format_coord(ys[0])}"]
        for i in range(n - 1):
            dx = dxs[i]
            c1x = xs[i] + dx / 3.0
            c1y = ys[i] + tangents[i] * (dx / 3.0)
            c2x = xs[i + 1] - dx / 3.0
            c2y = ys[i + 1] - tangents[i + 1] * (dx / 3.0)
            cmds.append(
                f"C {_format_coord(c1x)} {_format_coord(c1y)} "
                f"{_format_coord(c2x)} {_format_coord(c2y)} "
                f"{_format_coord(xs[i + 1])} {_format_coord(ys[i + 1])}"
            )
        return " ".join(cmds)

    # Fallback for non-monotonic paths: centripetal tangent scaling preserving C1 direction
    cmds = [f"M {_format_coord(pts[0, 0])} {_format_coord(pts[0, 1])}"]
    for i in range(n - 1):
        p_prev = pts[max(0, i - 1)]
        p0 = pts[i]
        p1 = pts[i + 1]
        p_next = pts[min(n - 1, i + 2)]
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < 1e-4:
            continue
        t0 = (p1 - p_prev) * tension
        t1 = (p_next - p0) * tension
        l0 = float(np.linalg.norm(t0))
        l1 = float(np.linalg.norm(t1))
        max_h = seg_len * 0.38
        if l0 > max_h:
            t0 = t0 * (max_h / l0)
        if l1 > max_h:
            t1 = t1 * (max_h / l1)
        c1 = p0 + t0
        c2 = p1 - t1
        cmds.append(
            f"C {_format_coord(c1[0])} {_format_coord(c1[1])} "
            f"{_format_coord(c2[0])} {_format_coord(c2[1])} "
            f"{_format_coord(p1[0])} {_format_coord(p1[1])}"
        )
    return " ".join(cmds)


def _contour_to_smooth_svg_subpath(pts: np.ndarray) -> Optional[str]:
    """
    Convert a closed contour polygon (shape `(N, 2)` in float coords) into a
    corner-preserving smooth Cubic Bézier SVG subpath (`C x1 y1 x2 y2 x y`).
    Sharp corners (turning angle >= 58 deg) stay crisp; curved arcs become
    silky-smooth Bézier curves without overshoot.
    """
    n = int(len(pts))
    if n < 3:
        return None
    if n <= 4:
        cmds = [f"M {_format_coord(pts[0, 0])} {_format_coord(pts[0, 1])}"]
        for px, py in pts[1:]:
            cmds.append(f"L {_format_coord(px)} {_format_coord(py)}")
        cmds.append("Z")
        return " ".join(cmds)

    # Compute sharp-corner mask via turning angle at each vertex
    is_corner = np.zeros(n, dtype=bool)
    tangents = np.zeros((n, 2), dtype=np.float32)
    for i in range(n):
        p_prev = pts[(i - 1) % n]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 < 1e-4 or l2 < 1e-4:
            is_corner[i] = True
            continue
        cos_ang = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
        # cos(58 deg) ≈ 0.53: turning angle >= 58 deg is a sharp corner
        if cos_ang <= 0.53:
            is_corner[i] = True
        else:
            chord = p_next - p_prev
            clen = float(np.linalg.norm(chord))
            if clen > 1e-4:
                tangents[i] = chord / clen

    cmds = [f"M {_format_coord(pts[0, 0])} {_format_coord(pts[0, 1])}"]
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < 1e-3:
            continue
        if is_corner[i] and is_corner[(i + 1) % n]:
            cmds.append(f"L {_format_coord(p1[0])} {_format_coord(p1[1])}")
            continue

        handle_len = min(seg_len * 0.30, seg_len * 0.22 + 0.35)
        if is_corner[i]:
            c1 = p0 + (p1 - p0) * 0.25
        else:
            c1 = p0 + tangents[i] * handle_len
        if is_corner[(i + 1) % n]:
            c2 = p1 - (p1 - p0) * 0.25
        else:
            c2 = p1 - tangents[(i + 1) % n] * handle_len

        cmds.append(
            f"C {_format_coord(c1[0])} {_format_coord(c1[1])} "
            f"{_format_coord(c2[0])} {_format_coord(c2[1])} "
            f"{_format_coord(p1[0])} {_format_coord(p1[1])}"
        )
    cmds.append("Z")
    return " ".join(cmds)


def _trace_mask_to_subpaths(mask_hi: np.ndarray, scale: float, pad: float) -> list[str]:
    """Trace a 3x upscaled binary mask into smooth sub-pixel SVG subpaths."""
    contours, _ = cv2.findContours(mask_hi, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    subpaths: list[str] = []
    min_area_hi = 4.0 * scale * scale
    for contour in contours:
        if len(contour) < 3:
            continue
        if abs(float(cv2.contourArea(contour))) < min_area_hi:
            continue
        peri = cv2.arcLength(contour, True)
        if peri <= 0.0:
            continue
        eps = min(2.4, max(1.0, 0.0035 * peri))
        approx = cv2.approxPolyDP(contour, eps, True)
        if len(approx) < 3:
            approx = contour
        pts = approx.reshape(-1, 2).astype(np.float32) / float(scale) - float(pad)
        sub = _contour_to_smooth_svg_subpath(pts)
        if sub:
            subpaths.append(sub)
    return subpaths


def vectorize_icon(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> Optional[tuple[str, str]]:
    """
    Convert a cropped icon RGB patch into an editable SVG string and median
    foreground hex color using 3x sub-pixel contour tracing, corner-preserving
    Cubic Bézier curve fitting, and optional 2-color layer separation.

    Returns `(svg_markup, foreground_hex)` or `None` if no foreground contours
    can be extracted.
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return None
    h, w = patch.shape[:2]
    if h < 4 or w < 4:
        return None

    # Pad by 2px with exterior bg so strokes touching bbox edges close cleanly,
    # then upscale 3x with bicubic interpolation for smooth sub-pixel curves.
    pad = 2
    scale = 3
    padded = cv2.copyMakeBorder(
        patch[:, :, :3],
        pad,
        pad,
        pad,
        pad,
        borderType=cv2.BORDER_CONSTANT,
        value=(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2])),
    )
    hi_rgb = cv2.resize(
        padded,
        ((w + 2 * pad) * scale, (h + 2 * pad) * scale),
        interpolation=cv2.INTER_CUBIC,
    ).astype(np.float32)

    bg = np.array(bg_rgb, dtype=np.float32)
    dist_hi = np.linalg.norm(hi_rgb - bg, axis=2)

    mask_hi = (dist_hi >= 28.0).astype(np.uint8) * 255
    if int(np.count_nonzero(mask_hi)) < 4 * scale * scale:
        # Fallback: adaptive Otsu threshold on luminance delta
        lum = 0.2126 * hi_rgb[:, :, 0] + 0.7152 * hi_rgb[:, :, 1] + 0.0722 * hi_rgb[:, :, 2]
        bg_lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
        delta = np.clip(np.abs(lum - bg_lum), 0.0, 255.0).astype(np.uint8)
        if int(delta.max()) < 12:
            return None
        _, mask_hi = cv2.threshold(delta, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if int(np.count_nonzero(mask_hi)) < 4 * scale * scale:
            return None

    # Sample peak-contrast foreground color (top 30% contrast pixels) on unpadded
    # original patch so 1px strokes never wash out into anti-aliased edge blends.
    rgb_orig = patch[:, :, :3].astype(np.float32)
    dist_orig = np.linalg.norm(rgb_orig - bg, axis=2)
    orig_fg_mask = dist_orig >= 28.0
    if int(np.count_nonzero(orig_fg_mask)) < 4:
        fg_pixels = hi_rgb[mask_hi > 0]
        fg_d = dist_hi[mask_hi > 0]
    else:
        fg_pixels = rgb_orig[orig_fg_mask]
        fg_d = dist_orig[orig_fg_mask]
    peak_cut = float(np.percentile(fg_d, 70)) if fg_d.size >= 6 else 0.0
    peak_px = fg_pixels[fg_d >= peak_cut] if fg_d.size >= 6 else fg_pixels
    med_rgb = np.median(peak_px if peak_px.shape[0] > 0 else fg_pixels, axis=0)
    fg_hex = rgb_to_hex(int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]))

    # Detect clean 2-color icons (e.g. bell + red notification dot, 2-tone logo)
    path_elements: list[str] = []
    if fg_pixels.shape[0] >= 24:
        centered = fg_pixels - np.mean(fg_pixels, axis=0, keepdims=True)
        cov = (centered.T @ centered) / max(float(fg_pixels.shape[0]), 1.0)
        sec_std = float(np.sqrt(max(0.0, float(np.linalg.eigvalsh(cov)[1]))))
        if sec_std >= 18.0:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
            _, k_labels, k_centers = cv2.kmeans(
                fg_pixels.astype(np.float32),
                2,
                None,
                criteria,
                2,
                cv2.KMEANS_PP_CENTERS,
            )
            c0, c1 = k_centers[0], k_centers[1]
            c_dist = float(np.linalg.norm(c0 - c1))
            frac0 = float(np.mean(k_labels == 0))
            frac1 = 1.0 - frac0
            if c_dist >= 55.0 and min(frac0, frac1) >= 0.07:
                # Order dominant color first, accent color on top
                order = [0, 1] if frac0 >= frac1 else [1, 0]
                fg_hex = rgb_to_hex(
                    int(round(k_centers[order[0]][0])),
                    int(round(k_centers[order[0]][1])),
                    int(round(k_centers[order[0]][2])),
                )
                d0 = np.linalg.norm(hi_rgb - k_centers[0], axis=2)
                d1 = np.linalg.norm(hi_rgb - k_centers[1], axis=2)
                for ci in order:
                    layer_bool = (mask_hi > 0) & ((d0 <= d1) if ci == 0 else (d1 < d0))
                    layer_mask = layer_bool.astype(np.uint8) * 255
                    layer_subs = _trace_mask_to_subpaths(layer_mask, float(scale), float(pad))
                    if layer_subs:
                        lhex = rgb_to_hex(
                            int(round(k_centers[ci][0])),
                            int(round(k_centers[ci][1])),
                            int(round(k_centers[ci][2])),
                        )
                        path_elements.append(
                            f'<path d="{" ".join(layer_subs)}" fill="{lhex}" fill-rule="evenodd"/>'
                        )

    if not path_elements:
        subpaths = _trace_mask_to_subpaths(mask_hi, float(scale), float(pad))
        if not subpaths:
            return None
        path_elements.append(
            f'<path d="{" ".join(subpaths)}" fill="{fg_hex}" fill-rule="evenodd"/>'
        )

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
        f'{"".join(path_elements)}'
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
    using tight vertical ridge contrast, vertical non-maximum suppression (to
    prevent double/triple bands), and high-contrast peak color sampling.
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

    # Tight vertical ridge offset (2-4px) prevents single gridlines from splitting
    # into twin bands and rejects broad area-fill shading steps.
    step = max(2, min(4, int(round(inner_h / 110.0))))
    if inner_h <= step * 2 + 2:
        step = max(1, (inner_h - 3) // 2)
    ridge = np.zeros((inner_h, inner_w), dtype=bool)
    ridge_strength = np.zeros((inner_h, inner_w), dtype=np.float32)
    diff_up = np.linalg.norm(inner[step:-step] - inner[: -2 * step], axis=2)
    diff_dn = np.linalg.norm(inner[step:-step] - inner[2 * step :], axis=2)
    min_diff = np.minimum(diff_up, diff_dn)
    med_lum = float(np.median(inner))
    ridge_thresh = 5.0 if med_lum >= 200.0 else 5.5
    # Reject high-chroma colored curve/fill edges from triggering neutral gridlines
    neutral_ok = np.abs(chroma[step:-step] - bg_chroma) <= 28.0
    ridge[step:-step] = (
        (min_diff >= ridge_thresh) & non_curve[step:-step] & neutral_ok
    )
    ridge_strength[step:-step] = np.where(ridge[step:-step], min_diff, 0.0)

    # Compute row coverage strictly over non-masked columns so tooltips/curves
    # never suppress true gridlines or create fake step-edge lines.
    valid_cols = np.maximum(1, np.sum(non_curve, axis=1))
    row_cov = np.sum(ridge, axis=1) / valid_cols
    candidate_rows = np.nonzero(row_cov >= 0.14)[0]
    grid_rows_list: list[int] = []
    for r in candidate_rows.tolist():
        xs = np.nonzero(ridge[r])[0]
        if (
            xs.size >= 6
            and int(xs[0]) <= int(inner_w * 0.28)
            and int(xs[-1]) >= int(inner_w * 0.72)
        ):
            grid_rows_list.append(r)
    if not grid_rows_list:
        return []

    # Group contiguous rows into single gridline bands
    max_band_thick = max(5, min(10, int(round(inner_h / 45.0))))
    bands: list[list[int]] = []
    for r in grid_rows_list:
        if not bands or r > bands[-1][-1] + 2:
            bands.append([r])
        else:
            bands[-1].append(r)

    raw_candidates: list[tuple[float, float, str, bool]] = []  # (score, y, hex, dashed)
    for band in bands:
        if len(band) > max_band_thick:
            continue
        band_scores = [float(np.sum(ridge_strength[r])) for r in band]
        peak_idx = int(np.argmax(band_scores))
        peak_r = band[peak_idx]
        y_center = float(np.mean(band)) + float(oy)
        band_mask = ridge[band, :]
        band_pixels = inner[band, :, :][band_mask]
        band_str = ridge_strength[band, :][band_mask]
        if band_pixels.size == 0:
            continue
        # Sample true gridline color from top 75th-95th contrast ridge pixels
        # (avoids anti-aliased background averaging that washes gridlines invisible).
        p75 = float(np.percentile(band_str, 75))
        peak_px = band_pixels[band_str >= p75]
        med = np.median(peak_px if peak_px.size > 0 else band_pixels, axis=0)
        on_1d = np.any(band_mask, axis=0).astype(np.int8)
        transitions = int(np.count_nonzero(np.diff(on_1d) == 1))
        is_dashed = transitions >= 5 and float(np.mean(on_1d)) < 0.82
        raw_candidates.append(
            (
                float(np.mean(ridge_strength[peak_r, ridge[peak_r]])) * float(row_cov[peak_r]),
                y_center,
                rgb_to_hex(int(med[0]), int(med[1]), int(med[2])),
                is_dashed,
            )
        )

    # Vertical non-maximum suppression: keep the strongest gridline within min_gap
    min_gap = max(12.0, inner_h * 0.08)
    raw_candidates.sort(key=lambda item: -item[0])
    kept: list[tuple[float, str, bool]] = []
    for _score, gy, ghex, is_dashed in raw_candidates:
        if any(abs(gy - ky) < min_gap for ky, _, _ in kept):
            continue
        kept.append((gy, ghex, is_dashed))
        if len(kept) >= 7:
            break

    kept.sort(key=lambda item: item[0])
    return kept


def _detect_chart_highlight_dots(
    curve_mask: np.ndarray,
    inner: np.ndarray,
    ox: int,
    oy: int,
    accent_hex: str,
    bg_hex: str,
) -> list[tuple[float, float, float, str, str]]:
    """
    Detect circular highlight dot markers sitting on top of a line chart curve
    (e.g. peak dot in Mobile Portfolio or active Nov tooltip dot in Dashboard)
    by measuring local vertical stroke thickness along the curve mask.
    Returns `(cx, cy, radius, fill_hex, stroke_hex)` tuples.
    """
    inner_h, inner_w = curve_mask.shape
    if inner_w < 120 or inner_h < 60:
        return []

    # Measure vertical span of curve pixels per column
    col_thick = np.zeros(inner_w, dtype=np.float32)
    col_cy = np.zeros(inner_w, dtype=np.float32)
    for cx in range(inner_w):
        ys = np.nonzero(curve_mask[:, cx])[0]
        if ys.size >= 2:
            span = float(int(ys[-1]) - int(ys[0]) + 1)
            # Only treat solid compact spans (exclude curve + unrelated bottom bar)
            if span <= 40.0 and float(ys.size) >= span * 0.45:
                col_thick[cx] = span
                col_cy[cx] = 0.5 * (float(ys[0]) + float(ys[-1]))

    nonzero_t = col_thick[col_thick > 0]
    if nonzero_t.size < 20:
        return []
    base_thick = float(np.median(nonzero_t))
    # A circular marker dot has diameter >= max(base_thick * 1.9, 5.5px)
    min_dot_d = max(5.5, base_thick * 1.9)
    max_dot_d = max(28.0, base_thick * 6.5)

    bulge_cols = np.nonzero((col_thick >= min_dot_d) & (col_thick <= max_dot_d))[0]
    if bulge_cols.size < 3:
        return []

    # Group contiguous bulge columns into candidate dot spans
    groups: list[list[int]] = []
    for c in bulge_cols.tolist():
        if not groups or c > groups[-1][-1] + 3:
            groups.append([c])
        else:
            groups[-1].append(c)

    dots: list[tuple[float, float, float, str, str]] = []
    for grp in groups:
        gw = float(grp[-1] - grp[0] + 1)
        peak_col = max(grp, key=lambda c: float(col_thick[c]))
        gh = float(col_thick[peak_col])
        # Circular marker should be roughly square (aspect 0.65..1.55)
        if not (0.65 <= (gw / max(gh, 1.0)) <= 1.55):
            continue
        r = max(3.5, min(14.0, 0.5 * (0.5 * (gw + gh))))
        cx_f = 0.5 * (float(grp[0]) + float(grp[-1]))
        cy_f = float(col_cy[peak_col])
        # Sample center color for fill
        icx = max(0, min(inner_w - 1, int(round(cx_f))))
        icy = max(0, min(inner_h - 1, int(round(cy_f))))
        center_rgb = inner[icy, icx]
        fill_hex = rgb_to_hex(
            int(round(center_rgb[0])),
            int(round(center_rgb[1])),
            int(round(center_rgb[2])),
        )
        dots.append((cx_f + float(ox), cy_f + float(oy), round(r, 1), fill_hex, bg_hex))
        if len(dots) >= 2:
            break

    return dots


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
    ignore_full = np.zeros((h, w), dtype=bool)
    if mask_boxes:
        bg_u8 = np.array(bg_rgb, dtype=np.uint8)
        for mx1, my1, mx2, my2 in mask_boxes:
            cx1 = max(0, min(w, int(mx1)))
            cy1 = max(0, min(h, int(my1)))
            cx2 = max(0, min(w, int(mx2)))
            cy2 = max(0, min(h, int(my2)))
            if cx2 > cx1 and cy2 > cy1:
                working[cy1:cy2, cx1:cx2] = bg_u8
                # Expand boolean ignore mask by 6px so hard tooltip mask edges
                # never trigger phantom solid/dashed horizontal or vertical gridlines.
                ignore_full[
                    max(0, cy1 - 6) : min(h, cy2 + 6),
                    max(0, cx1 - 6) : min(w, cx2 + 6),
                ] = True

    pad = 4 if (h >= 40 and w >= 56) else 2
    inner = working[pad:-pad, pad:-pad, :3].astype(np.float32)
    ignore_inner = ignore_full[pad:-pad, pad:-pad]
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

    # Detect highlight dots BEFORE tracing the curve centerline so the curve
    # flows smoothly through the dot center instead of bulging over its top edge.
    bg_hex = rgb_to_hex(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]))
    highlight_dots = (
        _detect_chart_highlight_dots(curve_mask, inner, pad, pad, accent_hex, bg_hex)
        if (w >= 240 and h >= 100)
        else []
    )

    # Estimate typical stroke thickness so we trace centerline y_mid(x) cleanly
    span_samples: list[float] = []
    for cx in range(0, inner_w, max(2, inner_w // 48)):
        ys = np.nonzero(curve_mask[:, cx])[0]
        if ys.size >= 1:
            sp = float(int(ys[-1]) - int(ys[0]) + 1)
            if sp <= 24.0:
                span_samples.append(sp)
    base_stroke_px = float(np.median(span_samples)) if span_samples else 3.0

    # Trace curve centerline y(x) sampled every 2-4px, smoothing across dot bulges
    step = max(2, min(4, inner_w // 60))
    raw_pts: list[tuple[float, float]] = []
    for cx in range(0, inner_w, step):
        gx = float(cx + pad)
        in_dot = next(
            (d for d in highlight_dots if abs(gx - d[0]) <= d[2] * 1.15), None
        )
        if in_dot is not None:
            raw_pts.append((gx, in_dot[1]))
            continue
        ys = np.nonzero(curve_mask[:, cx])[0]
        if ys.size > 0:
            sp = float(int(ys[-1]) - int(ys[0]) + 1)
            if sp <= max(14.0, base_stroke_px * 2.2):
                ymid = 0.5 * (float(ys[0]) + float(ys[-1]))
            else:
                ymid = float(ys[0]) + 0.5 * min(base_stroke_px, 6.0)
            raw_pts.append((gx, ymid + float(pad)))

    if len(raw_pts) < 4:
        return None

    x_span = raw_pts[-1][0] - raw_pts[0][0]
    if x_span < float(inner_w) * 0.30:
        return None

    # Smooth y(x) with 2 gentle passes of a 5-point Gaussian kernel to remove
    # pixel staircase jitter while keeping peak/trough amplitude intact.
    pts_arr = np.array(raw_pts, dtype=np.float32)
    if len(pts_arr) >= 7:
        k5 = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
        ys_s = pts_arr[:, 1].copy()
        for _ in range(2):
            ys_p = np.pad(ys_s, (2, 2), mode="edge")
            ys_s = np.convolve(ys_p, k5, mode="valid").astype(np.float32)
        ys_s[0] = pts_arr[0, 1]
        ys_s[-1] = pts_arr[-1, 1]
        pts_arr[:, 1] = ys_s

    # Use tighter Douglas-Peucker simplification so smooth bends retain enough
    # knots for our C1 Fritsch-Carlson Monotone Cubic Hermite spline.
    is_full_chart = w >= 240 and h >= 100
    poly_eps = 1.2 if is_full_chart else 0.8
    approx = cv2.approxPolyDP(
        pts_arr.reshape(-1, 1, 2), poly_eps, False
    ).reshape(-1, 2)
    if len(approx) < 2:
        approx = pts_arr

    line_d = _open_points_to_smooth_svg_path(approx)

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
    grid_exclude = curve_mask | ignore_inner
    if w >= 240 and h >= 100:
        gridlines = _detect_horizontal_gridlines(
            inner, dist, chroma, bg_chroma, pad, pad, curve_mask=grid_exclude
        )
        vlines = _detect_vertical_dashed_lines(inner, pad, pad, curve_mask=grid_exclude)
        # Filter vertical drop-lines to those aligned near a highlight dot when dots exist
        if highlight_dots and len(vlines) > 1:
            aligned_v = [
                vl
                for vl in vlines
                if any(abs(vl[0] - d[0]) <= max(18.0, d[2] * 3.0) for d in highlight_dots)
            ]
            if aligned_v:
                vlines = aligned_v
    else:
        gridlines = []
        vlines = []
    dash_px = max(4, min(14, int(round(w / 100.0))))
    grid_stroke_w = max(1.0, min(2.5, round(w / 520.0, 1)))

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
            f'{dash_attr} opacity="0.92"/>'
        )

    for vx, vy1, vy2, vhex in vlines:
        parts.append(
            f'<line x1="{_format_coord(vx)}" y1="{_format_coord(vy1)}" '
            f'x2="{_format_coord(vx)}" y2="{_format_coord(vy2)}" stroke="{vhex}" '
            f'stroke-width="{grid_stroke_w}" stroke-dasharray="{dash_px} {dash_px}" '
            f'opacity="0.92"/>'
        )

    if has_area_fill:
        y_bottom = min(float(h - pad), fill_y_max)
        area_d = (
            f"{line_d} "
            f"L {_format_coord(approx[-1][0])} {_format_coord(y_bottom)} "
            f"L {_format_coord(approx[0][0])} {_format_coord(y_bottom)} Z"
        )
        parts.append(f'<path d="{area_d}" fill="url(#chart-area-grad)"/>')

    curve_stroke_w = (
        round(max(3.0, min(5.5, base_stroke_px * 0.85)), 1)
        if (is_full_chart and w >= 700)
        else (2.5 if is_full_chart else max(2.0, min(4.2, round(base_stroke_px * 0.85, 1))))
    )
    parts.append(
        f'<path fill="none" stroke="{accent_hex}" stroke-width="{curve_stroke_w}" '
        f'stroke-linecap="round" stroke-linejoin="round" d="{line_d}"/>'
    )
    if is_full_chart:
        bg_lum = float(0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2])
        for dcx, dcy, dr, dfill, dstroke in highlight_dots:
            # Distinguish light-mode crisp bordered marker (e.g. blue dot with
            # solid white ring on PulseAI) from dark-mode glowing marker.
            if bg_lum >= 180.0:
                ring_sw = round(max(1.8, min(3.5, dr * 0.45)), 1)
                parts.append(
                    f'<circle cx="{_format_coord(dcx)}" cy="{_format_coord(dcy)}" '
                    f'r="{_format_coord(dr)}" fill="{dfill}" '
                    f'stroke="{dstroke}" stroke-width="{ring_sw}"/>'
                )
            else:
                parts.append(
                    f'<circle cx="{_format_coord(dcx)}" cy="{_format_coord(dcy)}" '
                    f'r="{_format_coord(dr * 1.85)}" fill="{accent_hex}" opacity="0.28"/>'
                )
                parts.append(
                    f'<circle cx="{_format_coord(dcx)}" cy="{_format_coord(dcy)}" '
                    f'r="{_format_coord(dr)}" fill="{dfill}"/>'
                )
    else:
        # Compact sparklines often finish with a crisp endpoint dot (e.g. NVDA/BTC/AAPL)
        end_x, end_y = float(approx[-1][0]), float(approx[-1][1])
        tail_x1 = max(0, int(round(end_x)) - pad - 6)
        tail_x2 = min(inner_w, int(round(end_x)) - pad + 4)
        if tail_x2 > tail_x1:
            tail_spans = [
                float(int(ys[-1]) - int(ys[0]) + 1)
                for cx in range(tail_x1, tail_x2)
                for ys in [np.nonzero(curve_mask[:, cx])[0]]
                if ys.size >= 2
            ]
            if tail_spans and max(tail_spans) >= max(5.0, base_stroke_px * 1.45):
                end_r = max(2.8, min(6.5, max(tail_spans) * 0.48))
                parts.append(
                    f'<circle cx="{_format_coord(end_x)}" cy="{_format_coord(end_y)}" '
                    f'r="{_format_coord(end_r)}" fill="{accent_hex}"/>'
                )
    parts.append("</svg>")
    return "".join(parts)


def is_donut_chart_patch(patch: np.ndarray, bg_rgb: tuple[int, int, int]) -> bool:
    """
    Return True if `patch` contains a circular donut/ring chart (hollow center
    surrounded by saturated colored annular arc segments spanning >= 60% of 360°).
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return False
    h, w = patch.shape[:2]
    if min(h, w) < 56:
        return False
    aspect = float(w) / max(float(h), 1.0)
    if not (0.82 <= aspect <= 1.22):
        return False

    rgb = patch[:, :, :3].astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    dist = np.linalg.norm(rgb - bg, axis=2)
    ring_mask = (chroma >= 28.0) & (dist >= 24.0)
    if int(np.count_nonzero(ring_mask)) < 40:
        return False

    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r_max = min(h, w) / 2.0
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    # Hollow center check (inner 38% radius should be mostly background/text, not solid chroma)
    core_mask = rr <= r_max * 0.38
    if int(np.count_nonzero(core_mask)) > 0:
        if float(np.mean(ring_mask[core_mask])) > 0.16:
            return False

    # Angular coverage check across 72 spokes in the outer annular band
    annulus_pts = ring_mask & (rr >= r_max * 0.52) & (rr <= r_max * 1.02)
    ys, xs = np.nonzero(annulus_pts)
    if ys.size < 40:
        return False

    radii = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    r_in = float(np.percentile(radii, 8))
    r_out = float(np.percentile(radii, 94))
    if r_out < r_max * 0.72 or r_in < r_out * 0.38 or (r_out - r_in) < max(4.0, r_out * 0.08):
        return False

    angles = np.degrees(np.arctan2(ys - cy, xs - cx)) % 360.0
    bins = np.floor(angles / 5.0).astype(np.int32)
    covered_bins = int(np.unique(bins).size)
    return covered_bins >= 44  # >= 61% of 72 angular bins


def vectorize_donut_chart(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> Optional[str]:
    """
    Reconstruct a donut/ring chart RGB patch into a clean, 100% native editable
    multi-segment SVG with exact annular arc `<path>` primitives.
    """
    if not is_donut_chart_patch(patch, bg_rgb):
        return None

    h, w = patch.shape[:2]
    rgb = patch[:, :, :3].astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    dist = np.linalg.norm(rgb - bg, axis=2)
    ring_mask = (chroma >= 26.0) & (dist >= 22.0)

    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r_max = min(h, w) / 2.0
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    annulus_pts = ring_mask & (rr >= r_max * 0.45) & (rr <= r_max * 1.02)
    ys, xs = np.nonzero(annulus_pts)
    if ys.size < 40:
        return None

    # Refine center from outer-ring bounding box for sub-pixel symmetry
    cx = 0.5 * (float(xs.min()) + float(xs.max()))
    cy = 0.5 * (float(ys.min()) + float(ys.max()))
    radii = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    r_in = float(np.percentile(radii, 6))
    r_out = float(np.percentile(radii, 95))
    stroke_w = max(4.0, r_out - r_in)
    r_mid = 0.5 * (r_in + r_out)
    r_sample_lo = r_in + stroke_w * 0.22
    r_sample_hi = r_out - stroke_w * 0.22

    # Sample color along 360 degree spokes around the ring midline
    spoke_rgbs: list[Optional[np.ndarray]] = []
    sample_radii = np.linspace(r_sample_lo, r_sample_hi, max(3, int(round(stroke_w * 0.6))))
    for deg in range(360):
        rad = np.deg2rad(float(deg))
        cos_a = float(np.cos(rad))
        sin_a = float(np.sin(rad))
        vals: list[np.ndarray] = []
        for sr in sample_radii:
            sx = int(round(cx + sr * cos_a))
            sy = int(round(cy + sr * sin_a))
            if 0 <= sx < w and 0 <= sy < h and ring_mask[sy, sx]:
                vals.append(rgb[sy, sx])
        if vals:
            spoke_rgbs.append(np.median(np.stack(vals, axis=0), axis=0))
        else:
            spoke_rgbs.append(None)

    # Group contiguous angles with matching RGB color into arc segments
    segments: list[list[object]] = []  # [start_deg, end_deg, list[np.ndarray]]
    for deg in range(360):
        col = spoke_rgbs[deg]
        if col is None:
            continue
        if segments and segments[-1][1] == deg - 1:
            ref_rgb = np.median(np.stack(segments[-1][2], axis=0), axis=0)  # type: ignore[arg-type]
            if float(np.linalg.norm(col - ref_rgb)) <= 42.0:
                segments[-1][1] = deg
                segments[-1][2].append(col)  # type: ignore[union-attr]
                continue
        segments.append([deg, deg, [col]])

    # Merge wrap-around segment crossing 359° -> 0°
    if len(segments) >= 2 and segments[0][0] == 0 and segments[-1][1] == 359:
        c_first = np.median(np.stack(segments[0][2], axis=0), axis=0)  # type: ignore[arg-type]
        c_last = np.median(np.stack(segments[-1][2], axis=0), axis=0)  # type: ignore[arg-type]
        if float(np.linalg.norm(c_first - c_last)) <= 42.0:
            segments[-1][1] = int(segments[0][1]) + 360  # type: ignore[arg-type]
            segments[-1][2].extend(segments[0][2])  # type: ignore[union-attr]
            segments.pop(0)

    # Filter out tiny <4° anti-aliased boundary slivers
    valid_segs: list[tuple[float, float, str]] = []
    for s_deg, e_deg, cols in segments:
        span = int(e_deg) - int(s_deg) + 1  # type: ignore[arg-type]
        if span < 4:
            continue
        med = np.median(np.stack(cols, axis=0), axis=0)  # type: ignore[arg-type]
        seg_hex = rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))
        valid_segs.append((float(s_deg), float(e_deg) + 1.0, seg_hex))

    if not valid_segs:
        return None

    # Detect whether donut arc segments use rounded end-caps by comparing
    # radial ink thickness right at segment tips (±0.5° inward) vs 8° inward.
    rounded_votes = 0
    cap_checks = 0
    for s_deg, e_deg, _ in valid_segs:
        if (e_deg - s_deg) < 18.0:
            continue
        for tip_d, in_d in ((s_deg + 0.5, s_deg + 8.0), (e_deg - 0.5, e_deg - 8.0)):
            def _spoke_thickness(deg_val: float) -> int:
                rad = np.deg2rad(deg_val)
                ca, sa = float(np.cos(rad)), float(np.sin(rad))
                cnt = 0
                for sr in np.linspace(r_in, r_out, max(8, int(round(stroke_w)))):
                    sx, sy = int(round(cx + sr * ca)), int(round(cy + sr * sa))
                    if 0 <= sx < w and 0 <= sy < h and ring_mask[sy, sx]:
                        cnt += 1
                return cnt

            t_tip = _spoke_thickness(tip_d)
            t_in = _spoke_thickness(in_d)
            if t_in >= 4:
                cap_checks += 1
                if t_tip <= t_in * 0.84:
                    rounded_votes += 1
    use_round_caps = cap_checks >= 2 and (rounded_votes / float(cap_checks)) >= 0.40
    cap_inset_deg = (
        float(np.degrees((stroke_w * 0.48) / max(r_mid, 1.0))) if use_round_caps else 0.0
    )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
    ]
    for s_deg, e_deg, seg_hex in valid_segs:
        sweep = e_deg - s_deg
        if sweep >= 356.0:
            parts.append(
                f'<circle cx="{_format_coord(cx)}" cy="{_format_coord(cy)}" '
                f'r="{_format_coord(r_mid)}" fill="none" stroke="{seg_hex}" '
                f'stroke-width="{_format_coord(stroke_w)}"/>'
            )
            continue
        if use_round_caps and sweep > cap_inset_deg * 2.0 + 2.0:
            s_draw = s_deg + cap_inset_deg
            e_draw = e_deg - cap_inset_deg
        else:
            s_draw, e_draw = s_deg, e_deg
        draw_sweep = e_draw - s_draw
        rad1 = np.deg2rad(s_draw)
        rad2 = np.deg2rad(e_draw)
        x1 = cx + r_mid * float(np.cos(rad1))
        y1 = cy + r_mid * float(np.sin(rad1))
        x2 = cx + r_mid * float(np.cos(rad2))
        y2 = cy + r_mid * float(np.sin(rad2))
        large_arc = 1 if draw_sweep > 180.0 else 0
        cap_attr = "round" if use_round_caps else "butt"
        parts.append(
            f'<path d="M {_format_coord(x1)} {_format_coord(y1)} '
            f'A {_format_coord(r_mid)} {_format_coord(r_mid)} 0 {large_arc} 1 '
            f'{_format_coord(x2)} {_format_coord(y2)}" '
            f'fill="none" stroke="{seg_hex}" stroke-width="{_format_coord(stroke_w)}" '
            f'stroke-linecap="{cap_attr}"/>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _detect_vertical_gridlines(
    inner: np.ndarray,
    dist: np.ndarray,
    chroma: np.ndarray,
    bg_chroma: float,
    curve_mask: Optional[np.ndarray] = None,
) -> list[tuple[float, str]]:
    """Detect subtle full-height solid vertical gridlines inside a chart."""
    inner_h, inner_w = inner.shape[:2]
    if inner_h < 40 or inner_w < 40:
        return []
    non_curve = (
        ~curve_mask
        if curve_mask is not None
        else np.ones((inner_h, inner_w), dtype=bool)
    )
    step = 3
    ridge = np.zeros((inner_h, inner_w), dtype=bool)
    ridge_str = np.zeros((inner_h, inner_w), dtype=np.float32)
    diff_l = np.linalg.norm(inner[:, step:-step] - inner[:, : -2 * step], axis=2)
    diff_r = np.linalg.norm(inner[:, step:-step] - inner[:, 2 * step :], axis=2)
    min_d = np.minimum(diff_l, diff_r)
    neutral_ok = np.abs(chroma[:, step:-step] - bg_chroma) <= 18.0
    ridge[:, step:-step] = (min_d >= 4.5) & non_curve[:, step:-step] & neutral_ok
    ridge_str[:, step:-step] = np.where(ridge[:, step:-step], min_d, 0.0)
    subtle = (
        (dist >= 4.5)
        & (dist <= 40.0)
        & (np.abs(chroma - bg_chroma) <= 14.0)
        & non_curve
    )
    grid_px = ridge | subtle
    # Normalize coverage by non-occluded rows so candles/volume bars crossing a
    # vertical gridline do not cause it to drop below threshold.
    valid_rows = np.maximum(1, np.sum(non_curve, axis=0))
    col_cov = np.sum(grid_px, axis=0) / valid_rows
    cand_cols = np.nonzero((col_cov >= 0.38) & (valid_rows >= inner_h * 0.25))[0]
    if cand_cols.size == 0:
        return []
    bands: list[list[int]] = []
    for c in cand_cols.tolist():
        if c < 8 or c > inner_w - 8:
            continue
        if not bands or c > bands[-1][-1] + 2:
            bands.append([c])
        else:
            bands[-1].append(c)
    raw_v: list[tuple[float, float, str]] = []
    for band in bands:
        if len(band) > 5:
            continue
        bmask = grid_px[:, band]
        bpx = inner[:, band, :][bmask]
        if bpx.size == 0:
            continue
        bstr = ridge_str[:, band][bmask]
        p75 = float(np.percentile(bstr, 75)) if bstr.size > 0 else 0.0
        peak_px = bpx[bstr >= p75] if p75 > 0 else bpx
        med = np.median(peak_px if peak_px.size > 0 else bpx, axis=0)
        score = float(np.mean(col_cov[band]))
        raw_v.append((score, float(np.mean(band)), rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))))
    # Horizontal non-maximum suppression so twin edges don't duplicate
    min_gap = max(24.0, inner_w * 0.08)
    raw_v.sort(key=lambda item: -item[0])
    vlines: list[tuple[float, str]] = []
    for _sc, gx, ghex in raw_v:
        if any(abs(gx - kx) < min_gap for kx, _ in vlines):
            continue
        vlines.append((gx, ghex))
        if len(vlines) >= 8:
            break
    vlines.sort(key=lambda item: item[0])
    return vlines


def is_candlestick_chart_patch(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
    dpi_scale: float = 1.0,
) -> bool:
    """
    Return True if `patch` is an OHLC candlestick chart containing repeating
    vertical green (bullish) and red (bearish) candle bodies across the plot.
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return False
    h, w = patch.shape[:2]
    if w < int(round(180 * dpi_scale)) or h < int(round(120 * dpi_scale)):
        return False
    # Candlestick chart plots are landscape (or near-square), never tall portrait
    # phone screens or full-page containers.
    aspect = float(w) / max(float(h), 1.0)
    if aspect < 1.05 or aspect > 4.0:
        return False

    rgb = patch[:, :, :3].astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)
    dist = np.linalg.norm(rgb - bg, axis=2)

    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    green = (g_ch > r_ch + 28.0) & (g_ch > b_ch + 14.0) & (dist >= 40.0)
    red = (r_ch > g_ch + 34.0) & (r_ch > b_ch + 18.0) & (dist >= 40.0)

    # Erode horizontally slightly to count genuine vertical candle bodies (not 1px noise)
    min_bw = max(2, int(round(2.5 * dpi_scale)))
    max_bw = max(18, int(round(16 * dpi_scale)))
    min_bh = max(5, int(round(5 * dpi_scale)))
    k_body = cv2.getStructuringElement(cv2.MORPH_RECT, (min_bw, 3))

    def _count_candles(mask_bool: np.ndarray) -> tuple[int, list[int], list[int]]:
        opened = cv2.morphologyEx(mask_bool.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_body)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(opened)
        xs_list: list[int] = []
        ws_list: list[int] = []
        for lbl in range(1, n_lbl):
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if (
                min_bw <= bw <= max_bw
                and bh >= min_bh
                and bh <= int(h * 0.55)
                and area >= int(bw * bh * 0.55)
            ):
                xs_list.append(int(stats[lbl, cv2.CC_STAT_LEFT]))
                ws_list.append(bw)
        return len(xs_list), xs_list, ws_list

    g_cnt, g_xs, g_ws = _count_candles(green)
    r_cnt, r_xs, r_ws = _count_candles(red)
    if g_cnt < 4 or r_cnt < 4 or (g_cnt + r_cnt) < 10:
        return False

    all_xs = g_xs + r_xs
    all_ws = g_ws + r_ws
    x_span = max(all_xs) - min(all_xs)
    if x_span < int(w * 0.35):
        return False
    # Candlestick bodies share a reasonably uniform bar width across the series
    ws_arr = np.array(all_ws, dtype=np.float32)
    if float(np.std(ws_arr) / max(float(np.mean(ws_arr)), 1.0)) > 0.55:
        return False
    return True


def vectorize_candlestick_chart(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
    mask_boxes: Sequence[tuple[int, int, int, int]] = (),
    dpi_scale: float = 1.0,
) -> Optional[str]:
    """
    Reconstruct an OHLC candlestick chart (green/red bodies, 1px centered wicks,
    moving-average line, volume histogram bars, subtle gridlines, and optional
    dashed current-price line) into clean, 100% native editable SVG markup.
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return None
    h, w = patch.shape[:2]
    if w < 120 or h < 80:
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

    rgb = working.astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)
    dist = np.linalg.norm(rgb - bg, axis=2)
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    bg_chroma = float(np.max(bg) - np.min(bg))

    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    # Separate bright candles from dimmer translucent volume bars at bottom
    green_all = (g_ch > r_ch + 16.0) & (g_ch > b_ch + 6.0) & (dist >= 16.0)
    red_all = (r_ch > g_ch + 18.0) & (r_ch > b_ch + 8.0) & (dist >= 16.0)
    green_bright = (g_ch > r_ch + 32.0) & (g_ch > b_ch + 14.0) & (dist >= 48.0)
    red_bright = (r_ch > g_ch + 36.0) & (r_ch > b_ch + 18.0) & (dist >= 48.0)

    # Detect moving-average line (distinct saturated purple/indigo/blue accent
    # not green/red; exclude 4px outer margins to avoid chart border bleed).
    ma_mask = (
        (chroma >= 42.0)
        & (b_ch > g_ch + 30.0)
        & (b_ch > r_ch - 35.0)
        & (dist >= 44.0)
        & ~green_all
        & ~red_all
    )
    ma_mask[:4, :] = False
    ma_mask[-4:, :] = False
    ma_mask[:, :4] = False
    ma_mask[:, -4:] = False

    # Detect horizontal & vertical subtle gridlines across chart background
    non_fg = ~(green_all | red_all | ma_mask)
    gridlines = _detect_horizontal_gridlines(
        rgb, dist, chroma, bg_chroma, 0, 0, curve_mask=~non_fg
    )
    vgridlines = _detect_vertical_gridlines(rgb, dist, chroma, bg_chroma, curve_mask=~non_fg)

    # Spatially separate the upper candlestick plot from the lower volume
    # histogram by locating the quiet horizontal gap between candle lows and
    # volume tops (prevents muted volume bars from being traced as mini-candles
    # with wicks!).
    fg_colored = green_all | red_all
    row_fg_cov = np.mean(fg_colored, axis=1)
    y_search_lo = int(h * 0.68)
    y_search_hi = int(h * 0.90)
    vol_top = int(h * 0.80)
    if y_search_hi > y_search_lo + 6:
        # Look for a quiet horizontal valley (cov < 0.03) below candles and above volume bars
        bottom_has_vol = float(np.max(row_fg_cov[int(h * 0.88) :])) >= 0.08
        if bottom_has_vol:
            valley_slice = row_fg_cov[y_search_lo:y_search_hi]
            # Prefer the lowest valley row that still sits above the volume cluster
            quiet = np.nonzero(valley_slice <= max(0.025, float(np.min(valley_slice)) + 0.015))[0]
            if quiet.size > 0:
                vol_top = y_search_lo + int(quiet[-1])
            else:
                vol_top = y_search_lo + int(np.argmin(valley_slice))

    # Extract bright candle bodies + centered wicks STRICTLY above `vol_top`
    min_bw = max(2, int(round(3.0 * dpi_scale)))
    max_bw = max(22, int(round(20 * dpi_scale)))
    k_body = cv2.getStructuringElement(cv2.MORPH_RECT, (min_bw, 3))

    candles: list[tuple[float, float, float, float, float, float, str]] = []
    # (bx, by, bw, bh, wick_y1, wick_y2, hex)

    for bright_mask, full_mask in ((green_bright, green_all), (red_bright, red_all)):
        candle_zone_bright = bright_mask[:vol_top, :]
        opened = cv2.morphologyEx(candle_zone_bright.astype(np.uint8) * 255, cv2.MORPH_OPEN, k_body)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(opened)
        for lbl in range(1, n_lbl):
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            if not (min_bw <= bw <= max_bw and bh >= 3 and bh <= int(h * 0.60)):
                continue
            body_px = rgb[by : by + bh, bx : bx + bw][bright_mask[by : by + bh, bx : bx + bw]]
            if body_px.size == 0:
                continue
            med = np.median(body_px, axis=0)
            chex = rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))

            # Trace thin vertical wick above and below the candle center column
            cx = bx + bw // 2
            wx1 = max(0, cx - max(1, int(round(1.5 * dpi_scale))))
            wx2 = min(w, cx + max(2, int(round(2.0 * dpi_scale))))
            wick_y1 = by
            gap_run = 0
            for yy in range(by - 1, max(0, by - int(h * 0.30)) - 1, -1):
                if np.any(full_mask[yy, wx1:wx2]):
                    wick_y1 = yy
                    gap_run = 0
                else:
                    gap_run += 1
                    if gap_run > max(3, int(round(3 * dpi_scale))):
                        break
            wick_y2 = by + bh
            gap_run = 0
            for yy in range(by + bh, min(vol_top, by + bh + int(h * 0.30))):
                if np.any(full_mask[yy, wx1:wx2]):
                    wick_y2 = yy + 1
                    gap_run = 0
                else:
                    gap_run += 1
                    if gap_run > max(3, int(round(3 * dpi_scale))):
                        break

            candles.append(
                (float(bx), float(by), float(bw), float(bh), float(wick_y1), float(wick_y2), chex)
            )

    if len(candles) < 6:
        return None

    # Detect bottom volume bars directly from `full_mask[vol_top:, :]` as clean,
    # flat-topped vertical rectangles anchored to a shared flat bottom baseline
    # (never carved up by `~bright_mask` or traced with candlestick wicks!).
    raw_vol_bars: list[tuple[float, float, float, float, str]] = []
    min_vol_h = max(4, int(round(4 * dpi_scale)))
    k_vol_close = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, int(round(4 * dpi_scale)))))
    for full_mask in (green_all, red_all):
        vol_band = full_mask[vol_top:, :].astype(np.uint8) * 255
        # Bridge any thin horizontal gridline cutting through a volume bar
        vol_closed = cv2.morphologyEx(vol_band, cv2.MORPH_CLOSE, k_vol_close)
        opened_v = cv2.morphologyEx(vol_closed, cv2.MORPH_OPEN, k_body)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(opened_v)
        for lbl in range(1, n_lbl):
            vx = int(stats[lbl, cv2.CC_STAT_LEFT])
            vy = int(stats[lbl, cv2.CC_STAT_TOP]) + vol_top
            vw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            vh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if (
                min_bw <= vw <= max_bw
                and vh >= min_vol_h
                and area >= int(vw * vh * 0.55)
            ):
                vpx = rgb[vy : vy + vh, vx : vx + vw][full_mask[vy : vy + vh, vx : vx + vw]]
                if vpx.size == 0:
                    continue
                med = np.median(vpx, axis=0)
                vhex = rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))
                raw_vol_bars.append((float(vx), float(vy), float(vw), float(vh), vhex))
    # Snap all volume bars cleanly to the shared bottom baseline and uniform bar width
    vol_bars: list[tuple[float, float, float, float, str]] = []
    if raw_vol_bars:
        vol_base = float(np.percentile([vy + vh for _, vy, _, vh, _ in raw_vol_bars], 85))
        base_tol = max(10.0, 12.0 * dpi_scale)
        aligned = [
            vb for vb in raw_vol_bars if abs((vb[1] + vb[3]) - vol_base) <= base_tol
        ]
        if aligned:
            med_vw = round(float(np.median([vb[2] for vb in aligned])), 1)
            for vx, vy, vw, vh, vhex in sorted(aligned, key=lambda b: b[0]):
                cx_v = vx + vw / 2.0
                snapped_h = max(float(min_vol_h), vol_base - vy)
                vol_bars.append((cx_v - med_vw / 2.0, vy, med_vw, snapped_h, vhex))

    # Detect horizontal dashed current-price line: check BOTH colored dashed lines
    # AND crisp neutral light-gray/white dashed lines (e.g. BTC/USD 98,410.50).
    price_line: Optional[tuple[float, str]] = None
    price_y_limit = min(vol_top - 4, int(h * 0.78))
    p_step = max(2, min(4, int(round(h / 120.0))))
    neutral_ridge = np.zeros((h, w), dtype=bool)
    if h > p_step * 2 + 2:
        du = np.linalg.norm(rgb[p_step:-p_step] - rgb[: -2 * p_step], axis=2)
        dd = np.linalg.norm(rgb[p_step:-p_step] - rgb[2 * p_step :], axis=2)
        # Current-price dashed line is distinctly brighter/higher-contrast than regular gridlines
        neutral_ridge[p_step:-p_step] = (
            (np.minimum(du, dd) >= 18.0) & non_fg[p_step:-p_step]
        )
    for mask_col in (neutral_ridge, green_all, red_all):
        row_cov = np.mean(mask_col[:price_y_limit, :], axis=1)
        cand_rows = np.nonzero((row_cov >= 0.12) & (row_cov <= 0.72))[0]
        best_pl: Optional[tuple[float, float, str]] = None
        for r in cand_rows.tolist():
            on_1d = mask_col[r, :].astype(np.int8)
            transitions = int(np.count_nonzero(np.diff(on_1d) == 1))
            xs_on = np.nonzero(on_1d)[0]
            if (
                transitions >= 8
                and xs_on.size >= 16
                and (int(xs_on[-1]) - int(xs_on[0])) >= int(w * 0.50)
            ):
                pxs = rgb[r, xs_on]
                p_dists = np.linalg.norm(pxs - bg, axis=1)
                p80 = float(np.percentile(p_dists, 80))
                bright_px = pxs[p_dists >= p80]
                med = np.median(bright_px if bright_px.size > 0 else pxs, axis=0)
                score = float(np.linalg.norm(med - bg)) * float(transitions)
                if best_pl is None or score > best_pl[0]:
                    best_pl = (
                        score,
                        float(r),
                        rgb_to_hex(int(med[0]), int(med[1]), int(med[2])),
                    )
        if best_pl is not None:
            price_line = (best_pl[1], best_pl[2])
            break

    # Trace moving-average overlay polyline with median jump-outlier filtering
    # so border/badge pixels never cause vertical spikes at left/right edges.
    ma_svg = ""
    if int(np.count_nonzero(ma_mask)) >= 30:
        step = max(2, min(5, w // 60))
        candle_x_min = min(c[0] for c in candles) - 8.0 * dpi_scale
        candle_x_max = max(c[0] + c[2] for c in candles) + 8.0 * dpi_scale
        raw_ma_pts: list[tuple[float, float]] = []
        for cx in range(0, w, step):
            if cx < candle_x_min or cx > candle_x_max:
                continue
            ys = np.nonzero(ma_mask[:price_y_limit, cx])[0]
            if ys.size > 0 and (int(ys[-1]) - int(ys[0])) <= int(22 * dpi_scale):
                raw_ma_pts.append((float(cx), float(np.median(ys))))
        # Reject isolated vertical jump outliers (> 28*dpi_scale from local median)
        ma_pts: list[tuple[float, float]] = []
        jump_limit = max(24.0, 28.0 * dpi_scale)
        for i, (px, py) in enumerate(raw_ma_pts):
            win_ys = [raw_ma_pts[j][1] for j in range(max(0, i - 2), min(len(raw_ma_pts), i + 3))]
            if abs(py - float(np.median(win_ys))) <= jump_limit:
                ma_pts.append((px, py))
        if len(ma_pts) >= 6:
            ma_med = np.median(rgb[ma_mask], axis=0)
            ma_hex = rgb_to_hex(int(ma_med[0]), int(ma_med[1]), int(ma_med[2]))
            # Resample onto a uniform x-grid so candle-occluded gaps interpolate
            # cleanly, smooth with a 5-point Gaussian kernel, and emit a fluid
            # Cubic Bézier spline that flows seamlessly over the candles.
            raw_xs = np.array([p[0] for p in ma_pts], dtype=np.float32)
            raw_ys = np.array([p[1] for p in ma_pts], dtype=np.float32)
            grid_n = max(12, min(48, int(round((raw_xs[-1] - raw_xs[0]) / max(8.0, 10.0 * dpi_scale)))))
            uni_xs = np.linspace(float(raw_xs[0]), float(raw_xs[-1]), grid_n, dtype=np.float32)
            uni_ys = np.interp(uni_xs, raw_xs, raw_ys).astype(np.float32)
            if grid_n >= 5:
                k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
                for _ in range(2):
                    padded_y = np.pad(uni_ys, (2, 2), mode="edge")
                    uni_ys = np.convolve(padded_y, k, mode="valid").astype(np.float32)
            smooth_pts = np.stack([uni_xs, uni_ys], axis=1)
            approx = cv2.approxPolyDP(
                smooth_pts.reshape(-1, 1, 2), max(1.0, 0.85 * dpi_scale), False
            ).reshape(-1, 2)
            if len(approx) >= 2:
                ma_d = _open_points_to_smooth_svg_path(approx)
                ma_sw = max(2.0, round(2.2 * dpi_scale, 1))
                ma_svg = (
                    f'<path d="{ma_d}" fill="none" stroke="{ma_hex}" '
                    f'stroke-width="{ma_sw}" stroke-linecap="round" '
                    f'stroke-linejoin="round" opacity="0.92"/>'
                )

    wick_w = max(1.0, round(1.4 * dpi_scale, 1))
    dash_px = max(4, min(12, int(round(w / 100.0))))
    grid_sw = max(1.0, min(2.0, round(w / 600.0, 1)))

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
    ]
    for gy, ghex, is_dashed in gridlines:
        dash_attr = f' stroke-dasharray="{dash_px} {dash_px}"' if is_dashed else ""
        parts.append(
            f'<line x1="0" y1="{_format_coord(gy)}" x2="{w}" y2="{_format_coord(gy)}" '
            f'stroke="{ghex}" stroke-width="{grid_sw}"{dash_attr} opacity="0.85"/>'
        )
    for gx, ghex in vgridlines:
        parts.append(
            f'<line x1="{_format_coord(gx)}" y1="0" x2="{_format_coord(gx)}" y2="{h}" '
            f'stroke="{ghex}" stroke-width="{grid_sw}" opacity="0.75"/>'
        )
    if price_line is not None:
        py, phex = price_line
        parts.append(
            f'<line x1="0" y1="{_format_coord(py)}" x2="{w}" y2="{_format_coord(py)}" '
            f'stroke="{phex}" stroke-width="{grid_sw}" '
            f'stroke-dasharray="{dash_px} {dash_px}" opacity="0.9"/>'
        )
    for vx, vy, vw, vh, vhex in vol_bars:
        parts.append(
            f'<rect x="{_format_coord(vx)}" y="{_format_coord(vy)}" '
            f'width="{_format_coord(vw)}" height="{_format_coord(vh)}" '
            f'rx="1" fill="{vhex}"/>'
        )
    for bx, by, bw, bh, wy1, wy2, chex in sorted(candles, key=lambda c: c[0]):
        cx = bx + bw / 2.0
        parts.append(
            f'<line x1="{_format_coord(cx)}" y1="{_format_coord(wy1)}" '
            f'x2="{_format_coord(cx)}" y2="{_format_coord(wy2)}" '
            f'stroke="{chex}" stroke-width="{wick_w}"/>'
        )
        parts.append(
            f'<rect x="{_format_coord(bx)}" y="{_format_coord(by)}" '
            f'width="{_format_coord(bw)}" height="{_format_coord(bh)}" '
            f'rx="1" fill="{chex}"/>'
        )
    if ma_svg:
        parts.append(ma_svg)
    parts.append("</svg>")
    return "".join(parts)


def vectorize_timeline_connector(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
) -> Optional[tuple[str, str]]:
    """
    Parametrically reconstruct a vertical timeline/flowchart connector
    (top glowing circle + crisp vertical stem + bottom glowing circle, e.g.
    IF -> THEN -> LIMIT purple step connectors) as clean editable SVG markup.
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return None
    h, w = patch.shape[:2]
    if h < 24 or w < 8:
        return None

    rgb = patch[:, :, :3].astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)
    chroma = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    dist = np.linalg.norm(rgb - bg, axis=2)

    accent = (chroma >= 35.0) & (dist >= 32.0)
    if int(np.count_nonzero(accent)) < 16:
        return None

    # Peak bright core (top 18% of distance+chroma, >= 68% of peak score)
    # isolates ONLY the crisp inner circles + thin stem, excluding soft glow halos.
    scores = dist + 0.8 * chroma
    a_scores = scores[accent]
    peak_score = float(np.percentile(a_scores, 98))
    core_thresh = max(float(np.percentile(a_scores, 82)), peak_score * 0.68)
    core = accent & (scores >= core_thresh)
    ys, xs = np.nonzero(core)
    if ys.size < 8:
        core_thresh = float(np.percentile(a_scores, 72))
        core = accent & (scores >= core_thresh)
        ys, xs = np.nonzero(core)
    if ys.size < 8:
        return None

    accent_rgb = np.median(rgb[core], axis=0)
    accent_hex = rgb_to_hex(int(accent_rgb[0]), int(accent_rgb[1]), int(accent_rgb[2]))

    cx = float(np.median(xs))
    y_top_edge = float(ys.min())
    y_bot_edge = float(ys.max())
    span_core = y_bot_edge - y_top_edge
    if span_core < 14.0:
        return None

    # Measure row widths of crisp core pixels to distinguish end-nodes from stem
    row_widths: list[tuple[int, float]] = []
    for y in range(int(y_top_edge), int(y_bot_edge) + 1):
        rxs = np.nonzero(core[y])[0]
        if rxs.size > 0:
            row_widths.append((y, float(int(rxs[-1]) - int(rxs[0]) + 1)))

    if not row_widths:
        return None
    mid_ws = [
        rw
        for y, rw in row_widths
        if y_top_edge + 0.32 * span_core <= y <= y_bot_edge - 0.32 * span_core
    ]
    stem_w = max(2.0, min(5.5, float(np.median(mid_ws)) if mid_ws else 3.0))

    top_ws = [rw for y, rw in row_widths if y <= y_top_edge + 0.26 * span_core]
    bot_ws = [rw for y, rw in row_widths if y >= y_bot_edge - 0.26 * span_core]
    raw_dot_d = float(np.percentile(top_ws + bot_ws, 85)) if (top_ws or bot_ws) else stem_w * 2.5
    # Cap dot diameter and glow radius proportionally to connector length so the
    # two glowing endpoints never collide into a thick peanut/hourglass blob.
    dot_d = max(stem_w * 2.2, min(raw_dot_d, span_core * 0.26, float(w) * 0.34))
    dot_r = round(max(3.5, dot_d / 2.0), 1)
    cy_top = round(y_top_edge + dot_r, 1)
    cy_bot = round(y_bot_edge - dot_r, 1)
    center_dist = max(8.0, cy_bot - cy_top)
    glow_r = round(min(float(w) * 0.44, dot_r * 2.05, center_dist * 0.34), 1)

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
        f'<circle cx="{_format_coord(cx)}" cy="{_format_coord(cy_top)}" r="{_format_coord(glow_r)}" fill="{accent_hex}" opacity="0.22"/>'
        f'<circle cx="{_format_coord(cx)}" cy="{_format_coord(cy_bot)}" r="{_format_coord(glow_r)}" fill="{accent_hex}" opacity="0.22"/>'
        f'<line x1="{_format_coord(cx)}" y1="{_format_coord(cy_top)}" x2="{_format_coord(cx)}" y2="{_format_coord(cy_bot)}" '
        f'stroke="{accent_hex}" stroke-width="{_format_coord(stem_w)}" stroke-linecap="round"/>'
        f'<circle cx="{_format_coord(cx)}" cy="{_format_coord(cy_top)}" r="{_format_coord(dot_r)}" fill="{accent_hex}"/>'
        f'<circle cx="{_format_coord(cx)}" cy="{_format_coord(cy_bot)}" r="{_format_coord(dot_r)}" fill="{accent_hex}"/>'
        f"</svg>"
    )
    return svg, accent_hex
