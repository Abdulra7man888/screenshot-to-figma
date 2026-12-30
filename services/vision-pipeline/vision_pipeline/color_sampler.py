from __future__ import annotations

from collections.abc import Sequence
import math
import re
from typing import Optional

import numpy as np
from PIL import Image

from vision_pipeline.models import (
    BoundingBox,
    DropShadowHint,
    GradientStopHint,
    LinearGradientHint,
    SampledColors,
    TextStyleRun,
)


def rgb_to_hex(r: int, g: int, b: int) -> str:
    rc = max(0, min(255, int(round(r))))
    gc = max(0, min(255, int(round(g))))
    bc = max(0, min(255, int(round(b))))
    return f"#{rc:02X}{gc:02X}{bc:02X}"


def _luminance(rgb: np.ndarray) -> float:
    return float(0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2])


def _extract_border_pixels(patch: np.ndarray, border_px: int = 2) -> np.ndarray:
    h, w, _ = patch.shape
    b = max(1, min(border_px, h // 2, w // 2))
    top = patch[:b, :, :].reshape(-1, 3)
    bottom = patch[h - b :, :, :].reshape(-1, 3)
    left = patch[:, :b, :].reshape(-1, 3)
    right = patch[:, w - b :, :].reshape(-1, 3)
    return np.concatenate([top, bottom, left, right], axis=0)


def _extract_inset_ring(patch: np.ndarray, inset: int = 3) -> np.ndarray:
    h, w, _ = patch.shape
    if h <= inset * 2 + 2 or w <= inset * 2 + 2:
        return _extract_border_pixels(patch, border_px=1)
    inner = patch[inset:-inset, inset:-inset, :]
    return _extract_border_pixels(inner, border_px=2)


def _detect_gradient(patch: np.ndarray, threshold: float = 28.0) -> bool:
    h, w, _ = patch.shape
    if h < 6 or w < 6:
        return False

    top_med = np.median(patch[:2, :, :].reshape(-1, 3), axis=0)
    mid_y = h // 2
    mid_v_med = np.median(patch[mid_y - 1 : mid_y + 1, :, :].reshape(-1, 3), axis=0)
    bot_med = np.median(patch[-2:, :, :].reshape(-1, 3), axis=0)

    v_dist = float(np.linalg.norm(top_med - bot_med))
    v_mid_interp = (top_med + bot_med) / 2.0
    if v_dist > threshold and float(np.linalg.norm(mid_v_med - v_mid_interp)) < v_dist * 0.35:
        return True

    left_med = np.median(patch[:, :2, :].reshape(-1, 3), axis=0)
    mid_x = w // 2
    mid_h_med = np.median(patch[:, mid_x - 1 : mid_x + 1, :].reshape(-1, 3), axis=0)
    right_med = np.median(patch[:, -2:, :].reshape(-1, 3), axis=0)

    h_dist = float(np.linalg.norm(left_med - right_med))
    h_mid_interp = (left_med + right_med) / 2.0
    if h_dist > threshold and float(np.linalg.norm(mid_h_med - h_mid_interp)) < h_dist * 0.35:
        return True

    return False


def _sample_mode_rgb(pixels: np.ndarray) -> np.ndarray:
    """
    Compute the exact dominant surface color via 4-unit quantized 3D RGB
    histogram mode, refined by the median of all pixels within ±8 RGB of the
    modal peak. Recovers true flat CSS hex values (±1 RGB) even when text,
    icons, borders, or inner badges occupy 25-40% of the patch.
    """
    if pixels.shape[0] == 0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float32)
    if pixels.shape[0] < 16:
        return np.median(pixels, axis=0)

    q = np.clip((pixels // 4).astype(np.int32), 0, 63)
    packed = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, counts = np.unique(packed, return_counts=True)
    top_val = int(vals[int(np.argmax(counts))])
    peak = np.array(
        [
            (top_val // 4096) * 4 + 2,
            ((top_val // 64) % 64) * 4 + 2,
            (top_val % 64) * 4 + 2,
        ],
        dtype=np.float32,
    )
    near = pixels[np.linalg.norm(pixels - peak, axis=1) <= 10.0]
    if near.shape[0] >= 4:
        return np.median(near, axis=0)
    return np.median(pixels, axis=0)


def sample_canvas_background(image: Image.Image) -> str:
    """
    Sample true root canvas background color. On portrait mobile screens where
    a dimmed top backdrop sits behind an elevated bottom modal sheet (e.g.
    #07090E top bar vs #131722 lower modal sheet), prefer the darker top
    backdrop so the elevated modal sheet preserves its distinct surface layer.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if h > w * 1.3 and h >= 400:
        top_band = arr[: max(6, int(h * 0.08)), :, :].reshape(-1, 3)
        bot_band = arr[int(h * 0.40) :, :4, :].reshape(-1, 3)
        top_mode = _sample_mode_rgb(top_band)
        bot_mode = _sample_mode_rgb(bot_band)
        # If the top band is distinctly darker/different from the lower side
        # edges (modal bottom sheet over dimmed backdrop), use the top backdrop.
        if (
            float(np.linalg.norm(top_mode - bot_mode)) >= 8.0
            and _luminance(top_mode) < _luminance(bot_mode) - 3.0
        ):
            return rgb_to_hex(int(top_mode[0]), int(top_mode[1]), int(top_mode[2]))

    border = _extract_border_pixels(arr, border_px=3)
    mode_rgb = _sample_mode_rgb(border)
    return rgb_to_hex(int(mode_rgb[0]), int(mode_rgb[1]), int(mode_rgb[2]))


def _sample_high_contrast_foreground(
    interior: np.ndarray,
    bg_rgb: np.ndarray,
) -> str:
    """
    Select the highest-contrast interior pixel cluster relative to the local
    background so thin/anti-aliased dark text on white cards and white text on
    blue buttons both get accurate ink hex colors.
    """
    if interior.size == 0:
        return "#0F172A" if _luminance(bg_rgb) > 128.0 else "#FFFFFF"

    # Weighted perceptual distance + luminance contrast
    diff = interior - bg_rgb
    color_dist = np.sqrt(
        0.30 * diff[:, 0] ** 2
        + 0.59 * diff[:, 1] ** 2
        + 0.11 * diff[:, 2] ** 2
    )
    bg_lum = _luminance(bg_rgb)
    lum = (
        0.2126 * interior[:, 0]
        + 0.7152 * interior[:, 1]
        + 0.0722 * interior[:, 2]
    )
    contrast_score = 0.65 * color_dist + 0.35 * np.abs(lum - bg_lum)

    fg_mask = contrast_score > 25.0
    if not np.any(fg_mask):
        return "#0F172A" if bg_lum > 128.0 else "#FFFFFF"

    fg_pixels = interior[fg_mask]
    fg_scores = contrast_score[fg_mask]

    # Top-contrast 20% cluster avoids anti-aliased edge bleed
    cutoff = float(np.percentile(fg_scores, 80))
    cluster = fg_pixels[fg_scores >= cutoff]
    fg_rgb = np.median(cluster, axis=0)
    return rgb_to_hex(int(fg_rgb[0]), int(fg_rgb[1]), int(fg_rgb[2]))


def sample_linear_gradient(
    patch: np.ndarray,
    is_circular: bool = False,
) -> Optional[LinearGradientHint]:
    """
    Fit a 2D RGB plane C(u, v) = c0 + gx*u + gy*v via 2-pass IRLS least squares
    to detect true CSS/UI linear gradients while rejecting text/icon outliers
    and flat solid fills. Returns exact angle matching Figma's gradient transform
    and 3 color stops (0.0, 0.5, 1.0), or None for solid/non-gradient surfaces.
    """
    h, w, _ = patch.shape
    if h < 20 or w < 28 or min(h, w) <= 6:
        return None

    # Inset to avoid borders and corner antialiasing
    inset_y = max(3, min(8, h // 6))
    inset_x = max(3, min(8, w // 6))
    inner = patch[inset_y : h - inset_y, inset_x : w - inset_x, :3].astype(np.float32)
    ih, iw = inner.shape[:2]
    if ih < 8 or iw < 8:
        return None

    # Strided sub-sampling for sub-millisecond CPU speed
    step_y = max(1, ih // 24)
    step_x = max(1, iw // 24)
    ys = np.arange(0, ih, step_y)
    xs = np.arange(0, iw, step_x)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    sub_rgb = inner[grid_y, grid_x]  # (ny, nx, 3)

    u = (grid_x.astype(np.float32) + float(inset_x)) / max(float(w - 1), 1.0) - 0.5
    v = (grid_y.astype(np.float32) + float(inset_y)) / max(float(h - 1), 1.0) - 0.5

    if is_circular:
        keep = (u * u + v * v) <= (0.38 * 0.38)
        u_flat = u[keep]
        v_flat = v[keep]
        rgb_flat = sub_rgb[keep]
    else:
        u_flat = u.reshape(-1)
        v_flat = v.reshape(-1)
        rgb_flat = sub_rgb.reshape(-1, 3)

    n_pts = int(u_flat.size)
    if n_pts < 16:
        return None

    A = np.stack([u_flat, v_flat, np.ones(n_pts, dtype=np.float32)], axis=1)
    coef, _, _, _ = np.linalg.lstsq(A, rgb_flat, rcond=None)
    pred = A @ coef
    res = np.linalg.norm(rgb_flat - pred, axis=1)

    # Pass 2 (IRLS): exclude text/icon outliers and refit on clean card surface
    inlier_thresh = max(14.0, float(np.percentile(res, 68)))
    inliers = res <= inlier_thresh
    if float(np.mean(inliers)) < 0.52 or int(np.count_nonzero(inliers)) < 12:
        return None

    A_in = A[inliers]
    rgb_in = rgb_flat[inliers]
    coef, _, _, _ = np.linalg.lstsq(A_in, rgb_in, rcond=None)
    pred_in = A_in @ coef
    res_in = np.linalg.norm(rgb_in - pred_in, axis=1)
    if float(np.median(res_in)) > 7.5:
        return None

    # Plane-fit R² check on inlier pixels: reject noisy or step-wise flat cards
    ss_res = float(np.sum((rgb_in - pred_in) ** 2))
    rgb_in_mean = np.mean(rgb_in, axis=0, keepdims=True)
    ss_tot = float(np.sum((rgb_in - rgb_in_mean) ** 2))
    if ss_tot <= 1e-6:
        return None
    r_squared = 1.0 - (ss_res / ss_tot)
    if r_squared < 0.85:
        return None

    # Reject flat solid cards where >= 60% of surface pixels sit within 6 RGB of
    # a single constant median color (prevents a single corner badge or left-aligned
    # text label from tilting a white card into a faint fake gradient).
    inlier_med = np.median(rgb_in, axis=0)
    flat_ratio = float(np.mean(np.linalg.norm(rgb_in - inlier_med, axis=1) <= 6.0))
    if flat_ratio >= 0.60:
        return None

    # Dominant gradient axis from the 2x3 Jacobian [gx; gy]
    J = coef[:2, :]  # shape (2, 3)
    _, svals, _ = np.linalg.svd(J, full_matrices=False)
    if svals.size == 0 or float(svals[0]) < 24.0:
        return None

    # Unit direction (dx, dy) maximizing color change
    u_svd, _, _ = np.linalg.svd(J, full_matrices=False)
    dx, dy = float(u_svd[0, 0]), float(u_svd[1, 0])
    # Orient consistently toward darker-or-higher-index endpoint (prefer top->bottom or left->right)
    if (abs(dx) >= abs(dy) and dx < 0) or (abs(dy) > abs(dx) and dy < 0):
        dx, dy = -dx, -dy

    # Evaluate start (t=-0.5), mid (t=0.0), end (t=+0.5) along (dx, dy)
    c0 = coef[2, :]
    step_vec = dx * coef[0, :] + dy * coef[1, :]
    c_start = np.clip(c0 - 0.5 * step_vec, 0.0, 255.0)
    c_mid = np.clip(c0, 0.0, 255.0)
    c_end = np.clip(c0 + 0.5 * step_vec, 0.0, 255.0)

    total_delta = float(np.linalg.norm(c_end - c_start))
    if total_delta < 38.0:
        return None

    # Strict monotonicity on fitted stops along the gradient direction
    grad_vec = c_end - c_start
    if (
        float(np.dot(c_mid - c_start, grad_vec)) <= 0.0
        or float(np.dot(c_end - c_mid, grad_vec)) <= 0.0
    ):
        return None

    # Empirical strict monotonicity across start/mid/end thirds along (dx, dy)
    t_in = A_in[:, 0] * dx + A_in[:, 1] * dy
    t_lo, t_hi = float(np.percentile(t_in, 33.3)), float(np.percentile(t_in, 66.7))
    low_mask = t_in <= t_lo
    mid_mask = (t_in > t_lo) & (t_in < t_hi)
    high_mask = t_in >= t_hi
    if (
        int(np.count_nonzero(low_mask)) >= 3
        and int(np.count_nonzero(mid_mask)) >= 3
        and int(np.count_nonzero(high_mask)) >= 3
    ):
        emp_start = np.median(rgb_in[low_mask], axis=0)
        emp_mid = np.median(rgb_in[mid_mask], axis=0)
        emp_end = np.median(rgb_in[high_mask], axis=0)
        emp_vec = emp_end - emp_start
        if (
            float(np.dot(emp_mid - emp_start, emp_vec)) <= 0.0
            or float(np.dot(emp_end - emp_mid, emp_vec)) <= 0.0
        ):
            return None

    # Match Figma createLinearGradientTransform(angleDeg):
    # rad = (angleDeg - 90) * pi / 180 -> (cos(rad), sin(rad)) == (dx, dy)
    angle_deg = round((math.degrees(math.atan2(dy, dx)) + 90.0) % 360.0, 1)
    start_hex = rgb_to_hex(int(c_start[0]), int(c_start[1]), int(c_start[2]))
    mid_hex = rgb_to_hex(int(c_mid[0]), int(c_mid[1]), int(c_mid[2]))
    end_hex = rgb_to_hex(int(c_end[0]), int(c_end[1]), int(c_end[2]))
    if start_hex == end_hex:
        return None

    return LinearGradientHint(
        angle=angle_deg,
        stops=[
            GradientStopHint(position=0.0, color=start_hex),
            GradientStopHint(position=0.5, color=mid_hex),
            GradientStopHint(position=1.0, color=end_hex),
        ],
    )


def sample_drop_shadow(
    arr: np.ndarray,
    bounds: BoundingBox,
) -> Optional[DropShadowHint]:
    """
    Detect a soft Gaussian exterior drop shadow directly beneath/around a card
    or floating tooltip by measuring monotonic luminance darkening across a
    1..10px exterior band relative to the clean parent surface 12..16px away.
    """
    img_h, img_w = arr.shape[:2]
    x1 = max(0, int(round(bounds.x)))
    y1 = max(0, int(round(bounds.y)))
    x2 = min(img_w, int(round(bounds.x2)))
    y2 = min(img_h, int(round(bounds.y2)))
    bw, bh = x2 - x1, y2 - y1
    if bw < 32 or bh < 20 or y2 + 14 > img_h:
        return None

    # Sample middle 56% of width to stay cleanly clear of rounded corners
    mx1 = x1 + max(4, int(bw * 0.22))
    mx2 = x2 - max(4, int(bw * 0.22))
    if mx2 - mx1 < 16:
        return None

    far_y1 = min(img_h - 2, y2 + 12)
    far_y2 = min(img_h, y2 + 16)
    if far_y2 <= far_y1:
        return None

    far_strip = arr[far_y1:far_y2, mx1:mx2, :3].astype(np.float32)
    parent_bg = np.median(far_strip.reshape(-1, 3), axis=0)
    # Require a reasonably clean exterior background (avoid busy neighbor elements)
    far_spread = float(np.median(np.linalg.norm(far_strip.reshape(-1, 3) - parent_bg, axis=1)))
    if far_spread > 10.0:
        return None

    parent_lum = _luminance(parent_bg)
    if parent_lum < 22.0:
        # Pure-black dark canvases cannot show a darker drop shadow
        return None

    near_band = arr[y2 + 1 : min(img_h, y2 + 11), mx1:mx2, :3].astype(np.float32)
    if near_band.shape[0] < 6:
        return None

    # Row-by-row luminance drop below parent_bg (positive = darker shadow)
    row_lums = (
        0.2126 * near_band[:, :, 0]
        + 0.7152 * near_band[:, :, 1]
        + 0.0722 * near_band[:, :, 2]
    )
    row_drops = parent_lum - np.median(row_lums, axis=1)

    near_drop = float(np.max(row_drops[:3]))
    mid_drop = float(np.mean(row_drops[3:6]))
    far_drop = float(np.mean(row_drops[6:]))

    # Physical Gaussian shadow: noticeable near edge, strictly decaying outward
    min_peak = 3.5 if parent_lum >= 200.0 else 5.0
    if near_drop < min_peak:
        return None
    if not (near_drop > mid_drop + 0.8 and mid_drop >= far_drop - 0.5 and far_drop < near_drop * 0.65):
        return None
    # Verify shadow runs smoothly across at least 60% of the middle card span
    first_rows_dark = (parent_lum - row_lums[:2]) >= (min_peak * 0.55)
    if float(np.mean(first_rows_dark)) < 0.60:
        return None

    # Estimate blur radius from half-maximum decay distance
    half_lvl = near_drop * 0.45
    reach = 2.0
    for d_idx, val in enumerate(row_drops.tolist(), start=1):
        if val >= half_lvl:
            reach = float(d_idx)
    radius = round(max(4.0, min(24.0, reach * 2.5)), 1)
    offset_y = round(max(1.0, min(10.0, reach * 0.75)), 1)
    opacity = round(max(0.05, min(0.28, (near_drop / max(parent_lum, 60.0)) * 2.2)), 2)

    return DropShadowHint(
        color="#0F172A" if parent_lum >= 160.0 else "#000000",
        opacity=opacity,
        offset_x=0.0,
        offset_y=offset_y,
        radius=radius,
    )


def _is_antialiasing_blend_stroke(
    stroke_rgb: np.ndarray,
    inner_rgb: np.ndarray,
    ext_rgb: Optional[np.ndarray],
) -> bool:
    """
    Return True when `stroke_rgb` is merely exterior background bleed (1px loose
    bbox) or a convex linear anti-aliasing blend between `inner_rgb` and `ext_rgb`
    (e.g. white pill on blue card -> light-blue halo; dark card on light canvas ->
    mid-gray halo; lime button on white footer -> pale-lime halo).
    """
    if ext_rgb is None:
        return False
    if float(np.linalg.norm(stroke_rgb - ext_rgb)) <= 9.5:
        return True
    vec = inner_rgb - ext_rgb
    v_norm_sq = float(np.dot(vec, vec))
    if v_norm_sq < 18.0 * 18.0:
        return False
    rel = stroke_rgb - ext_rgb
    t = float(np.dot(rel, vec)) / v_norm_sq
    if not (0.03 <= t <= 0.97):
        return False
    proj = ext_rgb + t * vec
    return float(np.linalg.norm(stroke_rgb - proj)) <= 11.0


def sample_region_colors(
    image: Image.Image,
    bounds: BoundingBox,
    border_px: int = 2,
    is_circular: bool = False,
    detect_effects: bool = False,
    full_arr: Optional[np.ndarray] = None,
    child_boxes: Sequence[BoundingBox] = (),
) -> SampledColors:
    """
    Sample dominant background color, optional border stroke hex (for bordered
    cards/circles), highest-contrast foreground/text hex color, and (when
    `detect_effects=True`) linear gradient + outer drop-shadow parameters.
    """
    rgb_img = image.convert("RGB")
    img_w, img_h = rgb_img.size

    x1 = max(0, min(img_w - 1, int(round(bounds.x))))
    y1 = max(0, min(img_h - 1, int(round(bounds.y))))
    x2 = max(x1 + 1, min(img_w, int(round(bounds.x2))))
    y2 = max(y1 + 1, min(img_h, int(round(bounds.y2))))

    src_full = (
        full_arr[:, :, :3].astype(np.float32)
        if full_arr is not None
        else np.asarray(rgb_img, dtype=np.float32)
    )
    patch = src_full[y1:y2, x1:x2]
    h, w, _ = patch.shape

    ext_parts: list[np.ndarray] = []
    if y1 >= 2:
        ext_parts.append(src_full[y1 - 2 : y1, x1:x2].reshape(-1, 3))
    if y2 + 2 <= img_h:
        ext_parts.append(src_full[y2 : y2 + 2, x1:x2].reshape(-1, 3))
    if x1 >= 2:
        ext_parts.append(src_full[y1:y2, x1 - 2 : x1].reshape(-1, 3))
    if x2 + 2 <= img_w:
        ext_parts.append(src_full[y1:y2, x2 : x2 + 2].reshape(-1, 3))
    ext_rgb: Optional[np.ndarray] = (
        np.median(np.concatenate(ext_parts, axis=0), axis=0)
        if any(p.size > 0 for p in ext_parts)
        else None
    )

    stroke_hex: Optional[str] = None
    if is_circular and h >= 16 and w >= 16:
        # For circular buttons/badges, sample interior fill from an inscribed
        # annulus (0.58R..0.78R) and stroke from the circular rim (0.90R..1.0R)
        # so the square bounding-box corners outside the circle never pollute fill.
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        radius = min(h, w) / 2.0
        yy, xx = np.ogrid[:h, :w]
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inner_annulus = patch[(rr >= radius * 0.58) & (rr <= radius * 0.78)]
        if inner_annulus.size > 0:
            bg_rgb = np.median(inner_annulus, axis=0)
        else:
            bg_rgb = np.median(_extract_inset_ring(patch, inset=4), axis=0)
        rim_pixels = patch[(rr >= radius * 0.88) & (rr <= radius * 1.0)]
        if rim_pixels.size > 0:
            rim_dists = np.linalg.norm(rim_pixels - bg_rgb, axis=1)
            distinct_rim = rim_dists >= 12.0
            if np.mean(distinct_rim) >= 0.25:
                stroke_rgb = np.median(rim_pixels[distinct_rim], axis=0)
                if not _is_antialiasing_blend_stroke(stroke_rgb, bg_rgb, ext_rgb):
                    stroke_hex = rgb_to_hex(
                        int(stroke_rgb[0]), int(stroke_rgb[1]), int(stroke_rgb[2])
                    )
    elif h >= 14 and w >= 14:
        inset = 5 if (h >= 28 and w >= 28) else 3
        inner_patch = patch[inset:-inset, inset:-inset, :]
        ih, iw = inner_patch.shape[:2]
        inner_surface = inner_patch.reshape(-1, 3)
        # Child-masked interstitial surface sampling: mask out enclosed cards,
        # text, charts, and icons so large panes (e.g. #F9FAFC main dashboard
        # background behind white cards) recover their exact gutter surface hex.
        if child_boxes and ih >= 8 and iw >= 8:
            uncovered = np.ones((ih, iw), dtype=bool)
            ox = x1 + inset
            oy = y1 + inset
            for cb in child_boxes:
                cx1 = max(0, min(iw, int(round(cb.x)) - ox - 2))
                cy1 = max(0, min(ih, int(round(cb.y)) - oy - 2))
                cx2 = max(0, min(iw, int(round(cb.x2)) - ox + 2))
                cy2 = max(0, min(ih, int(round(cb.y2)) - oy + 2))
                if cx2 > cx1 and cy2 > cy1:
                    uncovered[cy1:cy2, cx1:cx2] = False
            free_px = inner_patch[uncovered]
            if free_px.shape[0] >= 24:
                inner_surface = free_px
        bg_rgb = (
            _sample_mode_rgb(inner_surface)
            if inner_surface.size >= 16 * 3
            else np.median(_extract_inset_ring(patch, inset=4), axis=0)
        )
        # Inspect the outermost 2px border band (tolerant of ±1px box alignment).
        border_band = _extract_border_pixels(patch, border_px=2)
        border_dists = np.linalg.norm(border_band - bg_rgb, axis=1)
        bg_lum = _luminance(bg_rgb)
        border_thresh = 11.0 if bg_lum >= 240.0 else (14.0 if bg_lum <= 45.0 else 18.0)
        distinct_mask = border_dists >= border_thresh
        # Exclude rounded-corner exterior bleed on pill tracks by sampling the
        # straight middle 50% of top/bottom edges when verifying a real border.
        if np.mean(distinct_mask) >= 0.25:
            mid_x1 = max(0, w // 4)
            mid_x2 = max(mid_x1 + 1, w - w // 4)
            mid_edges = np.concatenate(
                [
                    patch[:2, mid_x1:mid_x2, :].reshape(-1, 3),
                    patch[h - 2 :, mid_x1:mid_x2, :].reshape(-1, 3),
                ],
                axis=0,
            )
            mid_dists = np.linalg.norm(mid_edges - bg_rgb, axis=1)
            if float(np.mean(mid_dists >= border_thresh)) >= 0.22:
                stroke_rgb = np.median(mid_edges[mid_dists >= border_thresh], axis=0)
                if not _is_antialiasing_blend_stroke(stroke_rgb, bg_rgb, ext_rgb):
                    stroke_hex = rgb_to_hex(
                        int(stroke_rgb[0]), int(stroke_rgb[1]), int(stroke_rgb[2])
                    )
    else:
        border_pixels = _extract_border_pixels(patch, border_px=border_px)
        bg_rgb = np.median(border_pixels, axis=0)

    background_hex = rgb_to_hex(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]))
    gradient_hint = (
        sample_linear_gradient(patch, is_circular=is_circular)
        if detect_effects
        else None
    )
    is_gradient = gradient_hint is not None or _detect_gradient(patch)

    drop_shadow_hint: Optional[DropShadowHint] = None
    if detect_effects and not is_circular:
        src_arr = (
            full_arr
            if full_arr is not None
            else np.asarray(rgb_img, dtype=np.uint8)
        )
        drop_shadow_hint = sample_drop_shadow(src_arr, bounds)

    inset = 2 if (h > 8 and w > 8) else (1 if (h > 4 and w > 4) else 0)
    interior = (
        patch[inset:-inset, inset:-inset, :].reshape(-1, 3)
        if inset > 0
        else patch.reshape(-1, 3)
    )
    foreground_hex = _sample_high_contrast_foreground(interior, bg_rgb)

    return SampledColors(
        background_hex=background_hex,
        foreground_hex=foreground_hex,
        stroke_hex=stroke_hex,
        is_gradient=is_gradient,
        gradient=gradient_hint,
        drop_shadow=drop_shadow_hint,
    )


def sample_peak_text_color(
    patch: np.ndarray,
    bg_rgb: np.ndarray,
) -> str:
    """
    Sample crisp foreground ink color for a TEXT patch from the 85th-95th
    percentile distance band relative to the local background median, avoiding
    anti-aliased fringe washout on both dark and light backgrounds.
    """
    pixels = patch.astype(np.float32).reshape(-1, 3)
    if pixels.size == 0:
        return "#0F172A" if _luminance(bg_rgb) > 128.0 else "#FFFFFF"

    bg = bg_rgb.astype(np.float32)
    dists = np.linalg.norm(pixels - bg, axis=1)

    fg_mask = dists >= 20.0
    if not np.any(fg_mask):
        fg_mask = dists >= 10.0
    if not np.any(fg_mask):
        return "#0F172A" if _luminance(bg) > 128.0 else "#FFFFFF"

    fg_pixels = pixels[fg_mask]
    fg_dists = dists[fg_mask]

    p85 = float(np.percentile(fg_dists, 85))
    p95 = float(np.percentile(fg_dists, 95))
    band = fg_pixels[(fg_dists >= p85) & (fg_dists <= p95)]
    if band.size == 0:
        band = fg_pixels[fg_dists >= p85]

    fg_rgb = np.median(band, axis=0)
    return rgb_to_hex(int(fg_rgb[0]), int(fg_rgb[1]), int(fg_rgb[2]))


def estimate_font_size_hint(
    patch: np.ndarray,
    bg_rgb: np.ndarray,
    text: str,
    box_height: float,
    box_width: float,
    is_mono: bool = False,
) -> Optional[float]:
    """
    Estimate true CSS/Figma fontSize directly from the rendered pixel ink height
    of glyphs in `patch`, compensating for ascenders/descenders/x-height so OCR
    polygon padding jitter (small 12px desktop pills vs 68px retina numpad digits
    vs 80px hero balances) never shrinks or inflates typography.
    """
    stripped = text.strip()
    if not stripped or "\n" in text or patch.ndim != 3 or patch.size == 0:
        return None
    ph, pw = patch.shape[:2]
    if ph < 5 or pw < 3:
        return None

    rgb = patch[:, :, :3].astype(np.float32)
    bg = bg_rgb.astype(np.float32)
    dist_2d = np.linalg.norm(rgb - bg, axis=2)

    fg_dists = dist_2d[dist_2d >= 18.0]
    if fg_dists.size < 4:
        return None

    peak_dist = float(np.percentile(fg_dists, 90))
    # Use a slightly tighter threshold (50% of peak contrast) to exclude 1px
    # anti-aliased vertical fringe pixels above cap-top and below baseline.
    ink_mask = dist_2d >= max(24.0, peak_dist * 0.50)
    ys, xs = np.nonzero(ink_mask)
    if ys.size < 4:
        return None

    # Ignore isolated 1-pixel noise specks at top/bottom rows by requiring >= 2
    # ink pixels (or >= 1 for tiny 1-char patches) on the bounding rows.
    row_counts = np.sum(ink_mask, axis=1)
    min_row_px = 1 if len(stripped) <= 2 or pw <= 14 else 2
    valid_rows = np.nonzero(row_counts >= min_row_px)[0]
    if valid_rows.size < 3:
        valid_rows = ys
    ink_h = float(int(valid_rows.max()) - int(valid_rows.min()) + 1)
    ink_w = float(int(xs.max()) - int(xs.min()) + 1)
    if ink_h < 4.0:
        return None

    # Ignore multi-line OCR crops where ink height far exceeds single-line proportion
    if len(stripped) >= 8 and ink_h > max(box_width * 0.45, 40.0) and box_height > ink_h * 1.4:
        return None

    has_real_desc = any(ch in stripped for ch in "gjpqy")
    has_tall = any(
        ch.isupper() or ch.isdigit() or ch in "bdfhklt!$%&()+/?[]{}#@|"
        for ch in stripped
    )
    has_light_ext = any(ch in stripped for ch in "$,;()")

    if has_tall and has_real_desc:
        ratio = 0.93
    elif has_tall:
        ratio = 0.78 if has_light_ext else 0.73
    elif has_real_desc:
        ratio = 0.75
    elif all(not ch.isalnum() for ch in stripped):
        ratio = 0.62
    else:
        # Pure x-height lowercase without ascenders or descenders (e.g. "vs", "more")
        ratio = 0.54

    # Subtract subtle sub-pixel anti-aliasing halo (~0.4px) on small desktop glyphs
    eff_ink_h = max(4.0, ink_h - (0.4 if ink_h <= 22.0 else 0.0))
    est = eff_ink_h / ratio

    # Width sanity guard: JetBrains Mono has a fixed ~0.60em glyph advance so
    # capping against ink_w / (len * 0.58) prevents large hero balances like
    # '$148,920.45' from colliding with adjacent pills.
    if len(stripped) >= 4 and ink_w > 0.0:
        if is_mono:
            width_guard = (ink_w / max(len(stripped) * 0.58, 1.0)) * 1.04
        else:
            width_guard = (ink_w / max(len(stripped) * 0.44, 1.0)) * 1.12
        est = min(est, width_guard)

    # Keep within sensible bounds relative to box height (supporting sub-1x captions down to 6.5px)
    lo = max(6.5, box_height * 0.42)
    hi = min(140.0, max(box_height * 1.38, eff_ink_h * 1.45))
    return round(float(max(lo, min(hi, est))), 2)


def detect_text_decoration(
    patch: np.ndarray,
    bg_rgb: np.ndarray,
    text: Optional[str] = None,
) -> Optional[str]:
    """
    Detect continuous horizontal STRIKETHROUGH (across glyph midline 0.36..0.68)
    or UNDERLINE (across glyph baseline/bottom 0.85..1.00) directly from pixel
    ink coverage, including across inter-word spaces.
    """
    stripped = (text or "").strip()
    if len(stripped) < 3 or patch.ndim != 3 or patch.size == 0:
        return None
    ph, pw = patch.shape[:2]
    if ph < 7 or pw < 18:
        return None

    rgb = patch[:, :, :3].astype(np.float32)
    bg = bg_rgb.astype(np.float32)
    dist = np.linalg.norm(rgb - bg, axis=2)
    fg_vals = dist[dist >= 16.0]
    if fg_vals.size < 10:
        return None
    p90 = float(np.percentile(fg_vals, 90))
    line_mask = dist >= max(15.0, p90 * 0.36)

    col_any = np.any(line_mask, axis=0)
    xs = np.nonzero(col_any)[0]
    if xs.size < 14:
        return None
    ix1, ix2 = int(xs[0]), int(xs[-1])
    span_w = ix2 - ix1 + 1
    if span_w < 16:
        return None

    row_any = np.nonzero(np.sum(line_mask[:, ix1 : ix2 + 1], axis=1) >= 2)[0]
    if row_any.size < 5:
        return None
    iy1, iy2 = int(row_any[0]), int(row_any[-1])
    ink_h = iy2 - iy1 + 1
    if ink_h < 6:
        return None

    sub = line_mask[iy1 : iy2 + 1, ix1 : ix2 + 1]
    row_cov = np.mean(sub, axis=1)

    def _max_false_run(row_bool: np.ndarray) -> int:
        best = cur = 0
        for val in row_bool.tolist():
            if not val:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
        return best

    # 1. Strikethrough: continuous horizontal line through middle [0.35..0.67] of ink height
    #    that bridges right across inter-glyph / inter-word vertical blank columns.
    mid_r1 = max(1, int(math.floor(ink_h * 0.35)))
    mid_r2 = min(ink_h - 1, int(math.ceil(ink_h * 0.67)) + 1)
    if mid_r2 > mid_r1:
        outer_rows = np.concatenate([row_cov[:mid_r1], row_cov[mid_r2:]])
        med_outer = float(np.median(outer_rows)) if outer_rows.size > 0 else 0.0
        for r in range(mid_r1, mid_r2):
            band = (sub[r] | sub[r + 1]) if (ink_h >= 13 and r + 1 < mid_r2) else sub[r]
            cov = float(np.mean(band))
            if cov < 0.90 or cov < med_outer + 0.32:
                continue
            if _max_false_run(band) > 1:
                continue
            up_end = max(1, r - 1)
            lo_start = min(ink_h - 1, r + (3 if (ink_h >= 13 and r + 1 < mid_r2) else 2))
            upper_blank = ~np.any(sub[:up_end, :], axis=0)
            lower_blank = ~np.any(sub[lo_start:, :], axis=0)
            inter_glyph_gaps = upper_blank & lower_blank
            if int(np.count_nonzero(inter_glyph_gaps)) >= 2 and float(np.mean(band[inter_glyph_gaps])) >= 0.75:
                return "STRIKETHROUGH"

    # 2. Underline: continuous horizontal line at bottom [0.85..1.00] bridging inter-glyph gaps
    bot_r1 = max(2, int(math.floor(ink_h * 0.85)))
    if bot_r1 < ink_h:
        body_blank = ~np.any(sub[: max(1, bot_r1 - 1), :], axis=0)
        gap_above = float(np.min(row_cov[max(1, bot_r1 - 2) : bot_r1]))
        for r in range(bot_r1, ink_h):
            band = sub[r]
            if float(np.mean(band)) >= 0.90 and gap_above <= 0.30 and _max_false_run(band) <= 1:
                if int(np.count_nonzero(body_blank)) >= 2 and float(np.mean(band[body_blank])) >= 0.75:
                    return "UNDERLINE"

    return None


def estimate_font_weight_hint(
    patch: np.ndarray,
    bg_rgb: np.ndarray,
    text_height: float,
    text: Optional[str] = None,
    is_mono: bool = False,
) -> int:
    """
    Scale-invariant font weight estimator (400, 500, 600, or 700) using
    continuous sub-pixel alpha-coverage mass divided by 4x bicubic contour
    skeleton length, deconvolved against the 1-pixel sampling grid PSF
    (sigma_grid = 0.85px) so sub-1x 9px captions and 4x 80px Retina headings
    share identical physical stroke-to-cap-height ratios.
    """
    if patch.ndim != 3 or patch.size == 0:
        return 700 if text_height >= 32.0 else (600 if text_height >= 24.0 else 400)

    rgb = patch[:, :, :3].astype(np.float32)
    bg = bg_rgb.astype(np.float32)
    dist_2d = np.linalg.norm(rgb - bg, axis=2)

    fg_dists = dist_2d[dist_2d >= 18.0]
    if fg_dists.size < 4:
        return 700 if text_height >= 32.0 else 400

    p95 = max(20.0, float(np.percentile(fg_dists, 95)))
    alpha = np.clip((dist_2d - p95 * 0.18) / max(p95 * 0.82, 1.0), 0.0, 1.0)
    ink_mask = alpha >= 0.38
    ys, xs = np.nonzero(ink_mask)
    if ys.size < 6:
        return 700 if text_height >= 32.0 else 400

    ink_h = max(5.0, float(int(ys.max()) - int(ys.min()) + 1))
    stripped = (text or "").strip()
    if stripped and any(ch in stripped for ch in "gjpqy"):
        cap_h = ink_h * (0.73 / 0.93)
    elif stripped and not any(
        ch.isupper() or ch.isdigit() or ch in "bdfhklt!$%&()+/?[]{}#@"
        for ch in stripped
    ):
        cap_h = ink_h * (0.73 / 0.54)
    else:
        cap_h = ink_h

    try:
        import cv2  # type: ignore[import-not-found]

        sub_alpha = alpha[
            int(ys.min()) : int(ys.max()) + 1,
            int(xs.min()) : int(xs.max()) + 1,
        ]
        padded_alpha = cv2.copyMakeBorder(
            sub_alpha, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0.0
        )
        scale = 4
        up_alpha = cv2.resize(
            padded_alpha,
            (
                max(4, padded_alpha.shape[1] * scale),
                max(4, padded_alpha.shape[0] * scale),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
        core_u8 = (up_alpha >= 0.50).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(core_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        perim = sum(float(cv2.arcLength(c, True)) for c in cnts) / float(scale)
        alpha_mass = float(np.sum(sub_alpha))
        if perim >= 4.0 and alpha_mass >= 3.0:
            skel_len = max(1.0, perim * 0.5)
            w_measured = alpha_mass / skel_len
            # Deconvolve 1-pixel raster sampling grid spread (sigma_grid = 0.85px)
            w_true = math.sqrt(max(0.09, w_measured * w_measured - 0.85 * 0.85))
            ratio = w_true / max(cap_h, 5.0)
            if is_mono:
                if ratio >= 0.118:
                    return 700
                if ratio >= 0.098:
                    return 600
                if ratio >= 0.082:
                    return 500
                return 400
            if ratio >= 0.146:
                return 700
            if ratio >= 0.124:
                return 600
            if ratio >= 0.108:
                return 500
            return 400
    except ImportError:
        pass

    tight_crop = alpha[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    density = float(np.mean(tight_crop))
    if density >= 0.36:
        return 700
    if density >= 0.28:
        return 600
    if density >= 0.22:
        return 500
    return 400


def _hex_to_rgb_vec(hex_color: str) -> np.ndarray:
    c = hex_color.lstrip("#")
    return np.array([int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)], dtype=np.float32)


def sample_text_styled_runs(
    patch: np.ndarray,
    bg_rgb: np.ndarray,
    text: str,
    default_hex: str,
) -> list[TextStyleRun]:
    """
    Detect mixed-color inline text spans within a single OCR line (e.g.
    '$1,027 / $1,200', 'Nov: $118,200 (+12.4%)', 'Checking •••• 4820 $8,240.50')
    by segmenting visual word ink clusters and sampling each word's peak ink
    color independently. Returns [] for uniform single-color text.
    """
    if not text or patch.ndim != 3 or patch.shape[1] < 36 or patch.shape[0] < 8:
        return []
    tokens = list(re.finditer(r"\S+", text))
    if len(tokens) < 2:
        return []

    h, w = patch.shape[:2]
    rgb = patch[:, :, :3].astype(np.float32)
    dist = np.linalg.norm(rgb - bg_rgb.astype(np.float32), axis=2)
    ink = dist >= 22.0
    col_has_ink = np.any(ink, axis=0)
    ink_cols = np.nonzero(col_has_ink)[0]
    if ink_cols.size < 12:
        return []

    ix1, ix2 = int(ink_cols[0]), int(ink_cols[-1])
    ink_span = max(1, ix2 - ix1 + 1)

    # Try exact visual word clustering first (gaps >= max(2, 0.14*h))
    gap_thresh = max(2, int(round(h * 0.14)))
    clusters: list[tuple[int, int]] = []
    cur_start: Optional[int] = None
    blank_run = 0
    for cx in range(ix1, ix2 + 1):
        if col_has_ink[cx]:
            if cur_start is None:
                cur_start = cx
            blank_run = 0
        else:
            if cur_start is not None:
                blank_run += 1
                if blank_run >= gap_thresh:
                    clusters.append((cur_start, cx - blank_run))
                    cur_start = None
                    blank_run = 0
    if cur_start is not None:
        clusters.append((cur_start, ix2))

    use_clusters = len(clusters) == len(tokens)
    total_chars = max(1, len(text))
    default_rgb = _hex_to_rgb_vec(default_hex)

    raw_runs: list[tuple[int, int, str, np.ndarray]] = []
    for idx, match in enumerate(tokens):
        s_idx, e_idx = match.start(), match.end()
        if use_clusters:
            sx1, sx2 = clusters[idx]
        else:
            sx1 = ix1 + int(round((s_idx / float(total_chars)) * ink_span))
            sx2 = ix1 + int(round((e_idx / float(total_chars)) * ink_span))
        sx1 = max(0, min(w - 1, sx1))
        sx2 = max(sx1 + 2, min(w, sx2 + 1))
        tok_patch = patch[:, sx1:sx2, :3]
        tok_hex = sample_peak_text_color(tok_patch, bg_rgb)
        tok_rgb = _hex_to_rgb_vec(tok_hex)
        raw_runs.append((s_idx, e_idx, tok_hex, tok_rgb))

    # Only emit styled runs when at least one token genuinely differs from
    # the line's dominant foreground color (>= 40 RGB distance).
    max_diff = max(float(np.linalg.norm(r[3] - default_rgb)) for r in raw_runs)
    if max_diff < 40.0:
        return []

    # Merge contiguous tokens with matching colors (<= 24 RGB) into clean spans
    merged: list[TextStyleRun] = []
    for s_idx, e_idx, tok_hex, tok_rgb in raw_runs:
        if float(np.linalg.norm(tok_rgb - default_rgb)) < 32.0:
            continue
        if merged and merged[-1].color is not None:
            prev_rgb = _hex_to_rgb_vec(merged[-1].color)
            if float(np.linalg.norm(tok_rgb - prev_rgb)) <= 24.0:
                merged[-1] = TextStyleRun(
                    start=merged[-1].start, end=e_idx, color=merged[-1].color
                )
                continue
        merged.append(TextStyleRun(start=s_idx, end=e_idx, color=tok_hex))

    return merged


_CODE_CLI_TOKENS = (
    "const ",
    "let ",
    "return ",
    "function ",
    "import ",
    "=>",
    "//",
    "::",
    "$ ",
    "> ",
)
_CODE_SYNTAX_CHARS = frozenset("{}[]();:=")


def detect_monospace_font(
    patch: np.ndarray,
    bg_rgb: np.ndarray,
    text: str,
) -> Optional[str]:
    """
    Detect monospace typography for:
    1. Tabular/monospace numeric readouts (e.g. Order Book prices '98,409.50',
       '1.428 BTC', timestamps '14:20PM', card digits '09/28'), and
    2. Source code & terminal/CLI lines (tokens like 'const ', 'let ',
       'return ', 'function ', 'import ', '=>', '//', '::', '$ ', '> ', or
       >= 2 syntax chars from '{}[]();:=')
    from character content + uniform horizontal glyph pitch.
    Returns 'JetBrains Mono' when monospace, else None.
    """
    stripped = text.strip()
    if len(stripped) < 4 or patch.ndim != 3 or patch.shape[1] < 24:
        return None

    has_code_token = any(tok in stripped for tok in _CODE_CLI_TOKENS)
    syntax_count = sum(1 for ch in stripped if ch in _CODE_SYNTAX_CHARS)
    is_code_or_terminal = has_code_token or syntax_count >= 2

    digit_count = sum(1 for ch in stripped if ch.isdigit())
    non_space = [ch for ch in stripped if not ch.isspace()]
    alpha_count = sum(1 for ch in non_space if ch.isalpha())
    # Generic numeric readout check (no hardcoded ticker letter allowlists):
    # digits must dominate (>= 45% of non-space chars) with at most a short
    # trailing/embedded unit or currency code (<= 4 alphabetic chars).
    is_numeric_readout = (
        digit_count >= 4
        and (digit_count / max(len(non_space), 1)) >= 0.45
        and alpha_count <= 4
    )

    if not (is_numeric_readout or is_code_or_terminal):
        return None

    # Measure horizontal glyph center-to-center pitch variance
    rgb = patch[:, :, :3].astype(np.float32)
    dist = np.linalg.norm(rgb - bg_rgb.astype(np.float32), axis=2)
    col_has_ink = np.any(dist >= 24.0, axis=0)
    glyph_centers: list[float] = []
    g_start: Optional[int] = None
    for cx in range(col_has_ink.size):
        if col_has_ink[cx]:
            if g_start is None:
                g_start = cx
        elif g_start is not None:
            if cx - g_start >= 2:
                glyph_centers.append(0.5 * (g_start + cx - 1))
            g_start = None
    if g_start is not None and col_has_ink.size - g_start >= 2:
        glyph_centers.append(0.5 * (g_start + col_has_ink.size - 1))

    if len(glyph_centers) < 4:
        return None
    pitches = np.diff(np.array(glyph_centers, dtype=np.float32))
    # Ignore wide word spaces (e.g. between '1.428' and 'BTC' or code tokens)
    med_p = float(np.median(pitches))
    if med_p <= 1.0:
        return None
    char_pitches = pitches[pitches <= med_p * 1.45]
    if char_pitches.size < 3:
        return None
    cv = float(np.std(char_pitches) / max(float(np.mean(char_pitches)), 1e-3))

    if is_code_or_terminal:
        if cv <= 0.18:
            return "JetBrains Mono"
        return None

    # Numeric/financial readout branch:
    # In proportional sans-serif fonts (e.g. Inter Bold "$128,450"), digits have
    # tabular pitch, but ',' and '.' are significantly narrower than digits
    # (creating a short pitch < 0.78 * med_p). True monospace fonts give ',' and
    # '.' the full fixed cell advance.
    if ("," in stripped or "." in stripped) and char_pitches.size >= 4:
        min_ratio = float(np.min(char_pitches)) / max(med_p, 1e-3)
        if min_ratio < 0.78:
            return None
    if cv <= 0.16:
        return "JetBrains Mono"
    return None


def sample_text_appearance(
    image: Image.Image,
    bounds: BoundingBox,
    text: Optional[str] = None,
    full_arr: Optional[np.ndarray] = None,
) -> tuple[SampledColors, int]:
    """
    Sample local background, peak-contrast foreground ink color (85th-95th
    percentile), and font weight hint (400/500/600/700) for a TEXT region.
    """
    rgb_img = image.convert("RGB")
    img_w, img_h = rgb_img.size

    x1 = max(0, min(img_w - 1, int(round(bounds.x))))
    y1 = max(0, min(img_h - 1, int(round(bounds.y))))
    x2 = max(x1 + 1, min(img_w, int(round(bounds.x2))))
    y2 = max(y1 + 1, min(img_h, int(round(bounds.y2))))

    arr = (
        full_arr.astype(np.float32)
        if full_arr is not None
        else np.asarray(rgb_img, dtype=np.float32)
    )
    patch = arr[y1:y2, x1:x2]

    # Sample local background from a 2px exterior ring around the tight text box
    # so dense glyphs do not skew the background median.
    ring_parts: list[np.ndarray] = []
    if y1 >= 2:
        ring_parts.append(arr[y1 - 2 : y1, x1:x2].reshape(-1, 3))
    if y2 + 2 <= img_h:
        ring_parts.append(arr[y2 : y2 + 2, x1:x2].reshape(-1, 3))
    if x1 >= 2:
        ring_parts.append(arr[y1:y2, x1 - 2 : x1].reshape(-1, 3))
    if x2 + 2 <= img_w:
        ring_parts.append(arr[y1:y2, x2 : x2 + 2].reshape(-1, 3))

    non_empty = [p for p in ring_parts if p.size > 0]
    if non_empty:
        bg_rgb = np.median(np.concatenate(non_empty, axis=0), axis=0)
    else:
        bg_rgb = np.median(_extract_border_pixels(patch, border_px=1), axis=0)

    background_hex = rgb_to_hex(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]))
    foreground_hex = sample_peak_text_color(patch, bg_rgb)
    weight_hint = estimate_font_weight_hint(patch, bg_rgb, bounds.height, text=text)

    return (
        SampledColors(
            background_hex=background_hex,
            foreground_hex=foreground_hex,
            stroke_hex=None,
            is_gradient=False,
        ),
        weight_hint,
    )


def sample_text_typography(
    image: Image.Image,
    bounds: BoundingBox,
    text: str,
    full_arr: Optional[np.ndarray] = None,
) -> tuple[SampledColors, int, Optional[str], list[TextStyleRun], Optional[float]]:
    """
    Full typography extractor: returns `(sampled_colors, font_weight_hint,
    font_family_hint, styled_runs, font_size_hint)` including exact pixel
    ink-measured font size, medial-axis weight, monospace detection, and
    mixed-color text runs.
    """
    sampled, _ = sample_text_appearance(
        image, bounds, text=text, full_arr=full_arr
    )
    img_w, img_h = image.size
    x1 = max(0, min(img_w - 1, int(round(bounds.x))))
    y1 = max(0, min(img_h - 1, int(round(bounds.y))))
    x2 = max(x1 + 1, min(img_w, int(round(bounds.x2))))
    y2 = max(y1 + 1, min(img_h, int(round(bounds.y2))))
    arr = (
        full_arr
        if full_arr is not None
        else np.asarray(image.convert("RGB"), dtype=np.uint8)
    )
    patch = arr[y1:y2, x1:x2]
    bg_rgb = _hex_to_rgb_vec(sampled.background_hex)
    styled_runs = sample_text_styled_runs(patch, bg_rgb, text, sampled.foreground_hex)
    family_hint = detect_monospace_font(patch, bg_rgb, text)
    is_mono = bool(family_hint and "mono" in family_hint.lower())
    weight_hint = estimate_font_weight_hint(
        patch, bg_rgb, bounds.height, text=text, is_mono=is_mono
    )
    size_hint = estimate_font_size_hint(
        patch, bg_rgb, text, bounds.height, bounds.width, is_mono=is_mono
    )
    return sampled, weight_hint, family_hint, styled_runs, size_hint


def sample_text_rich_appearance(
    image: Image.Image,
    bounds: BoundingBox,
    text: str,
    full_arr: Optional[np.ndarray] = None,
) -> tuple[SampledColors, int, Optional[str], list[TextStyleRun]]:
    """Backward-compatible wrapper returning 4-tuple typography appearance."""
    sampled, weight_hint, family_hint, styled_runs, _ = sample_text_typography(
        image, bounds, text, full_arr=full_arr
    )
    return sampled, weight_hint, family_hint, styled_runs
