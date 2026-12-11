from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from visual_verifier.metrics import compute_lpips, compute_ssim


def _make_sample_image(button_color: str = "#2563EB") -> Image.Image:
    img = Image.new("RGB", (320, 200), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 300, 180], fill="#FFFFFF", outline="#CBD5E1")
    draw.rectangle([40, 110, 200, 154], fill=button_color)
    return img


def test_identical_images_score_perfect_ssim_and_zero_lpips() -> None:
    img = _make_sample_image()
    assert compute_ssim(img, img.copy()) == pytest.approx(1.0)
    assert compute_lpips(img, img.copy(), use_torch=False) == pytest.approx(0.0)


def test_perturbed_images_score_measurably_worse() -> None:
    original = _make_sample_image(button_color="#2563EB")
    perturbed = _make_sample_image(button_color="#EF4444")

    ssim = compute_ssim(original, perturbed)
    lpips = compute_lpips(original, perturbed, use_torch=False)

    assert 0.0 <= ssim < 0.98
    assert 0.0 < lpips <= 1.0
