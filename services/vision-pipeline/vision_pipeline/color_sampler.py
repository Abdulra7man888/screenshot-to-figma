from __future__ import annotations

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


def _detect_gradient(patch: np.ndarray, threshold: float = 28.0) -> bool:
    h, w, _ = patch.shape
    if h < 6 or w < 6:
        return False

    # Check vertical gradient (top vs middle vs bottom)
    top_med = np.median(patch[:2, :, :].reshape(-1, 3), axis=0)
    mid_y = h // 2
    mid_v_med = np.median(patch[mid_y - 1 : mid_y + 1, :, :].reshape(-1, 3), axis=0)
    bot_med = np.median(patch[-2:, :, :].reshape(-1, 3), axis=0)

    v_dist = float(np.linalg.norm(top_med - bot_med))
    v_mid_interp = (top_med + bot_med) / 2.0
    if v_dist > threshold and float(np.linalg.norm(mid_v_med - v_mid_interp)) < v_dist * 0.35:
        return True

    # Check horizontal gradient (left vs middle vs right)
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


def sample_region_colors(
    image: Image.Image,
    bounds: BoundingBox,
    border_px: int = 2,
) -> SampledColors:
    """
    Sample dominant background color from border pixels of `bounds` and
    highest-contrast foreground/text color from interior pixels.
    """
    rgb_img = image.convert("RGB")
    img_w, img_h = rgb_img.size

    x1 = max(0, min(img_w - 1, int(round(bounds.x))))
    y1 = max(0, min(img_h - 1, int(round(bounds.y))))
    x2 = max(x1 + 1, min(img_w, int(round(bounds.x2))))
    y2 = max(y1 + 1, min(img_h, int(round(bounds.y2))))

    patch = np.asarray(rgb_img.crop((x1, y1, x2, y2)), dtype=np.float32)
    h, w, _ = patch.shape

    border_pixels = _extract_border_pixels(patch, border_px=border_px)
    bg_rgb = np.median(border_pixels, axis=0)
    background_hex = rgb_to_hex(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2]))

    is_gradient = _detect_gradient(patch)

    # Interior pixels (inset by 1px when region is large enough)
    if h > 4 and w > 4:
        interior = patch[1:-1, 1:-1, :].reshape(-1, 3)
    else:
        interior = patch.reshape(-1, 3)

    distances = np.linalg.norm(interior - bg_rgb, axis=1)
    fg_mask = distances > 35.0

    if np.any(fg_mask):
        fg_pixels = interior[fg_mask]
        fg_dists = distances[fg_mask]
        # Take the highest-contrast quartile to avoid anti-aliased edge bleed
        cutoff = float(np.percentile(fg_dists, 75))
        high_contrast = fg_pixels[fg_dists >= cutoff]
        fg_rgb = np.median(high_contrast, axis=0)
        foreground_hex = rgb_to_hex(
            int(fg_rgb[0]), int(fg_rgb[1]), int(fg_rgb[2])
        )
    else:
        foreground_hex = "#0F172A" if _luminance(bg_rgb) > 128.0 else "#FFFFFF"

    return SampledColors(
        background_hex=background_hex,
        foreground_hex=foreground_hex,
        is_gradient=is_gradient,
    )
