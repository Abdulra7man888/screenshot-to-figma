from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

_LPIPS_MODEL = None


class RegionMismatch(BaseModel):
    node_id: str
    node_type: str
    bounds: dict[str, float]
    ssim: float = Field(ge=0.0, le=1.0)
    lpips: float = Field(ge=0.0, le=1.0)
    error_score: float = Field(ge=0.0, le=1.0)


def _align_images(img_a: Image.Image, img_b: Image.Image) -> tuple[Image.Image, Image.Image]:
    a = img_a.convert("RGB")
    b = img_b.convert("RGB")
    if b.size != a.size:
        b = b.resize(a.size, Image.Resampling.BILINEAR)
    return a, b


def _box_mean(arr: np.ndarray, window: int) -> np.ndarray:
    h, w = arr.shape
    win = max(1, min(window, h, w))
    if win == 1:
        return arr

    # Pad with edge values so output matches input shape
    pad_before = win // 2
    pad_after = win - 1 - pad_before
    padded = np.pad(arr, ((pad_before, pad_after), (pad_before, pad_after)), mode="edge")

    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = cs.cumsum(axis=0).cumsum(axis=1)
    total = (
        cs[win:, win:]
        - cs[:-win, win:]
        - cs[win:, :-win]
        + cs[:-win, :-win]
    )
    return total / float(win * win)


def _channel_ssim(ch_a: np.ndarray, ch_b: np.ndarray, window_size: int) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = _box_mean(ch_a, window_size)
    mu_b = _box_mean(ch_b, window_size)

    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = np.maximum(0.0, _box_mean(ch_a * ch_a, window_size) - mu_a_sq)
    sigma_b_sq = np.maximum(0.0, _box_mean(ch_b * ch_b, window_size) - mu_b_sq)
    sigma_ab = _box_mean(ch_a * ch_b, window_size) - mu_ab

    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-12)
    return float(np.clip(np.mean(ssim_map), 0.0, 1.0))


def compute_ssim(img_a: Image.Image, img_b: Image.Image, window_size: int = 7) -> float:
    """Pure-NumPy multi-channel RGB windowed SSIM in [0.0, 1.0]. Identical images return 1.0."""
    a_img, b_img = _align_images(img_a, img_b)
    a = np.asarray(a_img, dtype=np.float64)
    b = np.asarray(b_img, dtype=np.float64)

    if np.array_equal(a, b):
        return 1.0

    scores = [
        _channel_ssim(a[:, :, ch], b[:, :, ch], window_size)
        for ch in range(3)
    ]
    return float(np.clip(sum(scores) / 3.0, 0.0, 1.0))


def _edge_magnitude(arr: np.ndarray) -> np.ndarray:
    gray = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return np.zeros_like(gray)
    gx = np.abs(np.diff(gray, axis=1, append=gray[:, -1:]))
    gy = np.abs(np.diff(gray, axis=0, append=gray[-1:, :]))
    return np.sqrt(gx * gx + gy * gy)


def _compute_multiscale_fallback_lpips(
    a_img: Image.Image,
    b_img: Image.Image,
) -> float:
    a0 = np.asarray(a_img, dtype=np.float64) / 255.0
    b0 = np.asarray(b_img, dtype=np.float64) / 255.0
    if np.array_equal(a0, b0):
        return 0.0

    scales = (1.0, 0.5, 0.25)
    weights = (0.5, 0.3, 0.2)
    total_dist = 0.0
    weight_sum = 0.0

    w0, h0 = a_img.size
    for scale, weight in zip(scales, weights):
        sw = max(2, int(round(w0 * scale)))
        sh = max(2, int(round(h0 * scale)))
        sa = (
            a0
            if scale == 1.0
            else np.asarray(
                a_img.resize((sw, sh), Image.Resampling.BILINEAR),
                dtype=np.float64,
            )
            / 255.0
        )
        sb = (
            b0
            if scale == 1.0
            else np.asarray(
                b_img.resize((sw, sh), Image.Resampling.BILINEAR),
                dtype=np.float64,
            )
            / 255.0
        )

        # Weighted perceptual RGB difference (redmean-inspired weights)
        diff = sa - sb
        color_dist = float(
            np.mean(
                np.sqrt(
                    0.30 * diff[:, :, 0] ** 2
                    + 0.59 * diff[:, :, 1] ** 2
                    + 0.11 * diff[:, :, 2] ** 2
                )
            )
        )
        edge_dist = float(np.mean(np.abs(_edge_magnitude(sa) - _edge_magnitude(sb))))
        scale_score = min(1.0, 0.75 * color_dist + 0.25 * edge_dist)

        total_dist += weight * scale_score
        weight_sum += weight

    return float(np.clip(total_dist / max(weight_sum, 1e-9), 0.0, 1.0))


def compute_lpips(
    img_a: Image.Image,
    img_b: Image.Image,
    use_torch: bool = True,
) -> float:
    """
    Compute perceptual distance in [0.0, 1.0] (0.0 = identical).
    Uses `lpips` + PyTorch when installed, falling back to a deterministic
    multi-scale color + structural distance on CPU-only/CI environments.
    """
    global _LPIPS_MODEL
    a_img, b_img = _align_images(img_a, img_b)

    if use_torch:
        try:
            import lpips  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]

            if _LPIPS_MODEL is None:
                _LPIPS_MODEL = lpips.LPIPS(net="alex")
                _LPIPS_MODEL.eval()

            ta = (
                torch.from_numpy(np.asarray(a_img, dtype=np.float32))
                .permute(2, 0, 1)
                .unsqueeze(0)
                / 127.5
                - 1.0
            )
            tb = (
                torch.from_numpy(np.asarray(b_img, dtype=np.float32))
                .permute(2, 0, 1)
                .unsqueeze(0)
                / 127.5
                - 1.0
            )
            with torch.no_grad():
                val = float(_LPIPS_MODEL(ta, tb).item())
            return float(np.clip(val, 0.0, 1.0))
        except ImportError:
            pass

    return _compute_multiscale_fallback_lpips(a_img, b_img)


def find_mismatched_regions(
    img_a: Image.Image,
    img_b: Image.Image,
    ir_doc: dict[str, Any],
    threshold: float = 0.10,
) -> list[RegionMismatch]:
    """
    Evaluate per-node patch error across all non-root IR nodes and return
    offending nodes whose combined perceptual error exceeds `threshold`.
    """
    a_img, b_img = _align_images(img_a, img_b)
    img_w, img_h = a_img.size
    mismatches: list[RegionMismatch] = []

    def walk(node: dict[str, Any], is_root: bool) -> None:
        if not is_root and node.get("visible") is not False:
            bounds = node.get("bounds") or {}
            x1 = max(0, min(img_w - 1, int(round(float(bounds.get("x", 0))))))
            y1 = max(0, min(img_h - 1, int(round(float(bounds.get("y", 0))))))
            w = max(0, int(round(float(bounds.get("width", 0)))))
            h = max(0, int(round(float(bounds.get("height", 0)))))
            x2 = max(x1 + 1, min(img_w, x1 + w))
            y2 = max(y1 + 1, min(img_h, y1 + h))

            if w >= 4 and h >= 4:
                patch_a = a_img.crop((x1, y1, x2, y2))
                patch_b = b_img.crop((x1, y1, x2, y2))
                p_ssim = compute_ssim(patch_a, patch_b)
                p_lpips = compute_lpips(patch_a, patch_b, use_torch=False)
                err = float(np.clip(0.5 * (1.0 - p_ssim) + 0.5 * p_lpips, 0.0, 1.0))

                if err >= threshold:
                    mismatches.append(
                        RegionMismatch(
                            node_id=str(node.get("id", "")),
                            node_type=str(node.get("type", "FRAME")),
                            bounds={
                                "x": float(bounds.get("x", 0)),
                                "y": float(bounds.get("y", 0)),
                                "width": float(bounds.get("width", 0)),
                                "height": float(bounds.get("height", 0)),
                            },
                            ssim=round(p_ssim, 4),
                            lpips=round(p_lpips, 4),
                            error_score=round(err, 4),
                        )
                    )

        for child in node.get("children") or []:
            if isinstance(child, dict):
                walk(child, is_root=False)

    root = ir_doc.get("root")
    if isinstance(root, dict):
        walk(root, is_root=True)

    mismatches.sort(key=lambda m: (-m.error_score, m.node_id))
    return mismatches
