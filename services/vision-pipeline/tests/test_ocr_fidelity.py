from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from layout_solver.compiler import IRCompiler
from layout_solver.models import (
    BoundingBox as SolverBoundingBox,
    DetectedElement as SolverDetectedElement,
    SampledColors as SolverSampledColors,
    VisionExtractionResult as SolverVisionExtractionResult,
)
from vision_pipeline.color_sampler import (
    estimate_font_weight_hint,
    sample_text_appearance,
)
from vision_pipeline.models import BoundingBox, OCRRegion
from vision_pipeline.ocr import (
    RapidOCREngine,
    _deduplicate_ocr_regions,
    _normalize_ocr_spacing,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("TotalPortfolioValue", "Total Portfolio Value"),
        ("WorkspaceOverview", "Workspace Overview"),
        ("Last30Days", "Last 30 Days"),
        ("Revenue&Growth", "Revenue & Growth"),
        ("Welcome back,Alex.Here", "Welcome back, Alex. Here"),
        # Preserved brands, tickers, units, currency, decimals
        ("PulseAI", "PulseAI"),
        ("NVDA", "NVDA"),
        ("BTC", "BTC"),
        ("AAPL", "AAPL"),
        ("1D", "1D"),
        ("1W", "1W"),
        ("3M", "3M"),
        ("ALL", "ALL"),
        ("24h", "24h"),
        ("142ms", "142ms"),
        ("$128,450", "$128,450"),
        ("4.82%", "4.82%"),
    ],
)
def test_normalize_ocr_spacing_restores_spaces_and_preserves_tokens(
    raw: str,
    expected: str,
) -> None:
    assert _normalize_ocr_spacing(raw) == expected


def test_peak_text_color_sampling_avoids_antialiasing_washout_dark_and_light() -> None:
    # 1. Thin anti-aliased white text (#F8FAFC) on dark card (#0F172A) with heavy gray halo
    dark_img = Image.new("RGB", (180, 48), "#0F172A")
    ddraw = ImageDraw.Draw(dark_img)
    # Anti-aliased fringe pixels (75% of foreground pixels)
    ddraw.rectangle([20, 14, 150, 26], fill="#64748B")
    ddraw.rectangle([22, 16, 148, 24], fill="#94A3B8")
    # Crisp 2px pure-ink core (~25% of foreground pixels)
    ddraw.rectangle([24, 19, 146, 21], fill="#F8FAFC")

    dark_colors, _ = sample_text_appearance(
        dark_img, BoundingBox(x=18, y=12, width=136, height=18)
    )
    assert dark_colors.background_hex == "#0F172A"
    assert dark_colors.foreground_hex == "#F8FAFC"

    # 2. Thin anti-aliased dark text (#0F172A) on white card (#FFFFFF) with light-gray halo
    light_img = Image.new("RGB", (180, 48), "#FFFFFF")
    ldraw = ImageDraw.Draw(light_img)
    ldraw.rectangle([20, 14, 150, 26], fill="#CBD5E1")
    ldraw.rectangle([22, 16, 148, 24], fill="#94A3B8")
    ldraw.rectangle([24, 19, 146, 21], fill="#0F172A")

    light_colors, _ = sample_text_appearance(
        light_img, BoundingBox(x=18, y=12, width=136, height=18)
    )
    assert light_colors.background_hex == "#FFFFFF"
    assert light_colors.foreground_hex == "#0F172A"


def test_font_weight_hint_distinguishes_thin_vs_bold_and_compiler_honors_it() -> None:
    # Thin regular stroke pattern on dark background
    thin_img = Image.new("RGB", (120, 18), "#0F172A")
    tdraw = ImageDraw.Draw(thin_img)
    for x in range(8, 112, 10):
        tdraw.line([(x, 3), (x, 14)], fill="#FFFFFF", width=1)
    thin_weight = estimate_font_weight_hint(
        np.asarray(thin_img, dtype=np.uint8),
        np.array([15, 23, 42], dtype=np.float32),
        18.0,
    )

    # Thick bold stroke pattern on dark background
    bold_img = Image.new("RGB", (120, 18), "#0F172A")
    bdraw = ImageDraw.Draw(bold_img)
    for x in range(8, 112, 10):
        bdraw.rectangle([x, 3, x + 5, 14], fill="#FFFFFF")
    bold_weight = estimate_font_weight_hint(
        np.asarray(bold_img, dtype=np.uint8),
        np.array([15, 23, 42], dtype=np.float32),
        18.0,
    )

    assert thin_weight == 400
    assert bold_weight >= 600

    # Verify IRCompiler uses font_weight_hint instead of font_size heuristic
    extraction = SolverVisionExtractionResult(
        image_width=320,
        image_height=100,
        canvas_background_hex="#0F172A",
        elements=[
            SolverDetectedElement(
                id="small-bold-badge",
                kind="TEXT",
                bounds=SolverBoundingBox(x=16, y=16, width=96, height=16),
                confidence=0.98,
                text="Active",
                font_weight_hint=700,
                colors=SolverSampledColors(
                    background_hex="#0F172A", foreground_hex="#10B981"
                ),
            )
        ],
        root_element_ids=["small-bold-badge"],
    )
    doc = IRCompiler().compile(extraction)
    text_node = doc["root"]["children"][0]
    assert text_node["fontSize"] < 18
    assert text_node["fontWeight"] == 700


def test_tiled_ocr_maps_coordinates_recovers_small_text_and_deduplicates() -> None:
    calls: list[tuple[int, int]] = []

    def fake_client(arr: np.ndarray):
        h, w = arr.shape[:2]
        calls.append((w, h))
        # Call 1: full 1200x800 image — detects "WorkspaceOverview" at low confidence,
        # misses small bottom-right "+ Create Project" button label.
        if len(calls) == 1:
            return (
                [
                    [
                        [[40.0, 30.0], [220.0, 30.0], [220.0, 54.0], [40.0, 54.0]],
                        "WorkspaceOverview",
                        0.84,
                    ]
                ],
                [0.01],
            )
        # Call 2: top-left tile (tx1=0, ty1=0, scale=1.5) — detects same label at higher conf
        if len(calls) == 2:
            return (
                [
                    [
                        [[60.0, 45.0], [330.0, 45.0], [330.0, 81.0], [60.0, 81.0]],
                        "WorkspaceOverview",
                        0.97,
                    ]
                ],
                [0.01],
            )
        # Call 5: bottom-right tile (tx1=480, ty1=320 for 1200x800 with 10% overlap, scale=1.5)
        # Detects "+ Create Project" at tile-local original offset (+120, +80) -> canvas (600, 400)
        if len(calls) == 5:
            return (
                [
                    [
                        [[180.0, 120.0], [360.0, 120.0], [360.0, 144.0], [180.0, 144.0]],
                        "+ Create Project",
                        0.93,
                    ]
                ],
                [0.01],
            )
        return ([], [0.01])

    img = Image.new("RGB", (1200, 800), "#FFFFFF")
    engine = RapidOCREngine(
        client=fake_client,
        tile_threshold=1000,
        tile_scale=1.5,
        tile_overlap=0.10,
    )
    regions = engine.extract_text(img)

    # 1 full pass + 4 (2x2) tiled upscaled passes
    assert len(calls) == 5
    assert calls[0] == (1200, 800)

    by_text = {r.text: r for r in regions}
    assert set(by_text.keys()) == {"Workspace Overview", "+ Create Project"}

    # Deduplication kept the higher-confidence tiled detection
    overview = by_text["Workspace Overview"]
    assert overview.confidence == pytest.approx(0.97)
    assert overview.bounds == BoundingBox(x=40.0, y=30.0, width=180.0, height=24.0)

    # Bottom-right tile coordinate mapping back to full 1200x800 canvas:
    # tx1 = 600 - 120 = 480, ty1 = 400 - 80 = 320; +180/1.5 = +120 -> x=600, +120/1.5 = +80 -> y=400
    cta = by_text["+ Create Project"]
    assert cta.bounds == BoundingBox(x=600.0, y=400.0, width=120.0, height=16.0)
    assert cta.confidence == pytest.approx(0.93)


def test_deduplicate_ocr_regions_prefers_longer_or_higher_confidence_match() -> None:
    deduped = _deduplicate_ocr_regions(
        [
            OCRRegion(
                text="Overv",
                bounds=BoundingBox(x=20, y=20, width=60, height=18),
                confidence=0.92,
            ),
            OCRRegion(
                text="Overview",
                bounds=BoundingBox(x=20, y=20, width=72, height=18),
                confidence=0.92,
            ),
        ],
        iou_threshold=0.5,
    )
    assert len(deduped) == 1
    assert deduped[0].text == "Overview"


def test_deduplicate_ocr_stitches_horizontal_tile_seam_fragments() -> None:
    deduped = _deduplicate_ocr_regions(
        [
            OCRRegion(
                text="Last active: Today, 14:02 · Tota",
                bounds=BoundingBox(x=60, y=500, width=360, height=18),
                confidence=0.94,
            ),
            OCRRegion(
                text="14:02 · Total triggers: 12",
                bounds=BoundingBox(x=310, y=500, width=260, height=18),
                confidence=0.95,
            ),
            OCRRegion(
                text="Every 28th · 50% Savings, 30% E",
                bounds=BoundingBox(x=60, y=560, width=350, height=18),
                confidence=0.93,
            ),
            OCRRegion(
                text="30% ETF, 20% Spend",
                bounds=BoundingBox(x=340, y=560, width=210, height=18),
                confidence=0.95,
            ),
        ]
    )
    assert [r.text for r in deduped] == [
        "Last active: Today, 14:02 · Total triggers: 12",
        "Every 28th · 50% Savings, 30% ETF, 20% Spend",
    ]
    assert deduped[0].bounds.x == pytest.approx(60.0)
    assert deduped[0].bounds.x2 == pytest.approx(570.0)


def test_normalize_ocr_spacing_strips_leading_magnifier_q_before_search() -> None:
    assert (
        _normalize_ocr_spacing("QSearch metrics, projects...")
        == "Search metrics, projects..."
    )
