from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image

from vision_pipeline.models import BoundingBox, SampledColors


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


def sample_canvas_background(image: Image.Image) -> str:
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    border = _extract_border_pixels(arr, border_px=3)
    med = np.median(border, axis=0)
    return rgb_to_hex(int(med[0]), int(med[1]), int(med[2]))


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


def sample_region_colors(
    image: Image.Image,
    bounds: BoundingBox,
    border_px: int = 2,
    is_circular: bool = False,
) -> SampledColors:
    """
    Sample dominant background color, optional border stroke hex (for bordered
    cards/circles), and highest-contrast foreground/text hex color for `bounds`.
    """
    rgb_img = image.convert("RGB")
    img_w, img_h = rgb_img.size

    x1 = max(0, min(img_w - 1, int(round(bounds.x))))
    y1 = max(0, min(img_h - 1, int(round(bounds.y))))
    x2 = max(x1 + 1, min(img_w, int(round(bounds.x2))))
    y2 = max(y1 + 1, min(img_h, int(round(bounds.y2))))

    patch = np.asarray(rgb_img.crop((x1, y1, x2, y2)), dtype=np.float32)
    h, w, _ = patch.shape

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
                stroke_hex = rgb_to_hex(
                    int(stroke_rgb[0]), int(stroke_rgb[1]), int(stroke_rgb[2])
                )
    elif h >= 14 and w >= 14:
        inset_ring = _extract_inset_ring(patch, inset=4)
        bg_rgb = np.median(inset_ring, axis=0)
        # Inspect the outermost 2px border band (tolerant of ±1px box alignment)
        border_band = _extract_border_pixels(patch, border_px=2)
        border_dists = np.linalg.norm(border_band - bg_rgb, axis=1)
        distinct_mask = border_dists >= 18.0
        if np.mean(distinct_mask) >= 0.25:
            stroke_rgb = np.median(border_band[distinct_mask], axis=0)
            stroke_hex = rgb_to_hex(
                int(stroke_rgb[0]), int(stroke_rgb[1]), int(stroke_rgb[2])
            )
    else:
        border_pixels = _extract_border_pixels(patch, border_px=border_px)
        bg_rgb = np.median(border_pixels, axis=0)

    background_hex = rgb_to_hex(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]))
    is_gradient = _detect_gradient(patch)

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


def estimate_font_weight_hint(
    patch: np.ndarray,
    bg_rgb: np.ndarray,
    text_height: float,
) -> int:
    """
    Estimate a Figma-compatible font weight hint (400, 500, 600, or 700) from
    foreground ink stroke density inside the tight text crop combined with text
    height.
    """
    if patch.ndim != 3 or patch.size == 0:
        return 700 if text_height >= 32.0 else (600 if text_height >= 24.0 else 400)

    rgb = patch[:, :, :3].astype(np.float32)
    bg = bg_rgb.astype(np.float32)
    dist_2d = np.linalg.norm(rgb - bg, axis=2)

    fg_dists = dist_2d[dist_2d >= 20.0]
    if fg_dists.size < 4:
        return 700 if text_height >= 32.0 else 400

    peak_dist = float(np.percentile(fg_dists, 90))
    ink_mask = dist_2d >= max(24.0, peak_dist * 0.45)
    ys, xs = np.nonzero(ink_mask)
    if ys.size < 4:
        return 700 if text_height >= 32.0 else 400

    tight_crop = ink_mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    density = float(np.mean(tight_crop))

    if text_height >= 32.0:
        if density >= 0.28:
            return 700
        if density >= 0.20:
            return 600
        return 500
    if text_height >= 22.0:
        if density >= 0.34:
            return 700
        if density >= 0.26:
            return 600
        if density >= 0.20:
            return 500
        return 400
    if density >= 0.40:
        return 700
    if density >= 0.32:
        return 600
    if density >= 0.24:
        return 500
    return 400


def sample_text_appearance(
    image: Image.Image,
    bounds: BoundingBox,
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

    arr = np.asarray(rgb_img, dtype=np.float32)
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
    weight_hint = estimate_font_weight_hint(patch, bg_rgb, bounds.height)

    return (
        SampledColors(
            background_hex=background_hex,
            foreground_hex=foreground_hex,
            stroke_hex=None,
            is_gradient=False,
        ),
        weight_hint,
    )
