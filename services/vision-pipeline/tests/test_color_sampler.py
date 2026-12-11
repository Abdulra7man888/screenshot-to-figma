from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from vision_pipeline.color_sampler import (
    sample_canvas_background,
    sample_region_colors,
)
from vision_pipeline.models import BoundingBox


def test_sample_solid_button_background_and_foreground_contrast() -> None:
    img = Image.new("RGB", (300, 120), "#F8FAFC")
    draw = ImageDraw.Draw(img)

    # Blue primary button with crisp white interior text bar
    draw.rectangle([40, 30, 240, 80], fill="#2563EB")
    draw.rectangle([80, 48, 200, 62], fill="#FFFFFF")

    assert sample_canvas_background(img) == "#F8FAFC"

    colors = sample_region_colors(
        img, BoundingBox(x=40, y=30, width=200, height=50)
    )
    assert colors.background_hex == "#2563EB"
    assert colors.foreground_hex == "#FFFFFF"
    assert colors.is_gradient is False


def test_sample_detects_linear_gradient() -> None:
    w, h = 200, 100
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / (h - 1)
        arr[y, :, 0] = int(round(30 * (1 - t) + 230 * t))
        arr[y, :, 1] = int(round(60 * (1 - t) + 180 * t))
        arr[y, :, 2] = int(round(200 * (1 - t) + 40 * t))

    img = Image.fromarray(arr, mode="RGB")
    colors = sample_region_colors(
        img, BoundingBox(x=0, y=0, width=float(w), height=float(h))
    )
    assert colors.is_gradient is True
