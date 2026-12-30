from __future__ import annotations

import json
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from vision_pipeline.color_sampler import detect_monospace_font
from vision_pipeline.detector import SAM2BoxRefiner, apply_photo_protection
from vision_pipeline.models import BoundingBox, DetectedElement, OCRRegion
from vision_pipeline.ocr import MockOCREngine
from vision_pipeline.pipeline import VisionPipeline
from vision_pipeline.semantic_planner import (
    SemanticLayoutPlanner,
    parse_semantic_plan_json,
    plan_to_elements,
)


def test_semantic_planner_parses_tree_and_protects_image_leaves() -> None:
    vlm_json = json.dumps(
        {
            "role": "ROOT",
            "name": "Root Canvas",
            "bbox": [0.0, 0.0, 1.0, 1.0],
            "children": [
                {
                    "role": "TOP_BAR",
                    "name": "TopBar",
                    "bbox": [0.0, 0.0, 1.0, 0.08],
                    "children": [],
                },
                {
                    "role": "IMAGE",
                    "name": "Hero Product Photo",
                    "bbox": [0.1, 0.12, 0.5, 0.72],
                    "children": [
                        {
                            "role": "CARD",
                            "name": "Should Be Stripped",
                            "bbox": [0.15, 0.2, 0.4, 0.5],
                        }
                    ],
                },
                {
                    "role": "GRID_CELL",
                    "name": "Calendar Cell",
                    "bbox": [0.55, 0.2, 0.75, 0.35],
                    "children": [],
                },
            ],
        }
    )

    plan = parse_semantic_plan_json(f"```json\n{vlm_json}\n```", 1000, 800, model="qwen2.5vl:7b")
    assert plan is not None
    elements = plan_to_elements(plan)

    # Child inside IMAGE was stripped automatically
    assert len(elements) == 3
    kinds = [e.kind for e in elements]
    assert kinds == ["CONTAINER", "IMAGE", "CONTAINER"]
    img_el = elements[1]
    assert img_el.bounds == BoundingBox(x=100.0, y=96.0, width=400.0, height=480.0)


def test_sam2_box_refiner_uses_mask_and_snaps_edges() -> None:
    # 1. Explicit SAM 2.1 mask callback returns pixel-exact bounds
    img = Image.new("RGB", (200, 200), "#FFFFFF")
    ImageDraw.Draw(img).rectangle([40, 50, 140, 150], fill="#1D4ED8")

    def fake_sam2_mask(arr: np.ndarray, _box: BoundingBox) -> np.ndarray:
        mask = np.zeros(arr.shape[:2], dtype=bool)
        mask[50:151, 40:141] = True
        return mask

    refiner = SAM2BoxRefiner(mask_fn=fake_sam2_mask)
    approx = DetectedElement(
        id="sem-img",
        kind="IMAGE",
        bounds=BoundingBox(x=34, y=44, width=112, height=112),
        confidence=0.9,
    )
    refined = refiner.refine_elements(img, [approx])
    assert refined[0].bounds == BoundingBox(x=40.0, y=50.0, width=101.0, height=101.0)

    # 2. Fallback deterministic edge-snapping when ONNX weights are absent
    edge_refiner = SAM2BoxRefiner(onnx_model_path="", snap_band_px=10)
    snapped = edge_refiner.refine_elements(img, [approx])
    assert abs(snapped[0].bounds.x - 40.0) <= 2.0
    assert abs(snapped[0].bounds.y - 50.0) <= 2.0


def test_photo_protection_eliminates_interior_shredding_and_ocr() -> None:
    photo = DetectedElement(
        id="photo-1",
        kind="IMAGE",
        bounds=BoundingBox(x=50, y=50, width=300, height=300),
        confidence=0.95,
    )
    interior_card = DetectedElement(
        id="shred-card",
        kind="CONTAINER",
        bounds=BoundingBox(x=80, y=90, width=120, height=100),
        confidence=0.8,
    )
    interior_icon = DetectedElement(
        id="shred-icon",
        kind="ICON",
        bounds=BoundingBox(x=200, y=120, width=32, height=32),
        confidence=0.8,
    )
    outside_btn = DetectedElement(
        id="cta-btn",
        kind="BUTTON",
        bounds=BoundingBox(x=400, y=200, width=140, height=44),
        confidence=0.9,
    )
    ocr_inside = OCRRegion(
        text="NIKE",
        bounds=BoundingBox(x=120, y=180, width=60, height=20),
        confidence=0.88,
    )
    ocr_outside = OCRRegion(
        text="Add to Cart",
        bounds=BoundingBox(x=420, y=210, width=100, height=20),
        confidence=0.96,
    )

    els, ocr = apply_photo_protection(
        [photo, interior_card, interior_icon, outside_btn],
        [ocr_inside, ocr_outside],
    )
    assert [e.id for e in els] == ["photo-1", "cta-btn"]
    assert [r.text for r in ocr] == ["Add to Cart"]


def test_vision_pipeline_integrates_semantic_planner_and_photo_protection() -> None:
    img = Image.new("RGB", (400, 300), "#F8FAFC")
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 220, 220], fill="#1E293B")
    draw.rectangle([60, 60, 140, 140], fill="#F97316")  # interior detail inside photo
    draw.rectangle([260, 100, 380, 144], fill="#2563EB")  # external CTA button
    buf = BytesIO()
    img.save(buf, format="PNG")

    planner = SemanticLayoutPlanner(
        call_fn=lambda _p, _b64: json.dumps(
            {
                "role": "ROOT",
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "children": [
                    {"role": "IMAGE", "name": "ProductPhoto", "bbox": [0.05, 0.066, 0.55, 0.733]}
                ],
            }
        )
    )
    pipe = VisionPipeline(
        ocr_engine=MockOCREngine([]),
        semantic_planner=planner,
    )
    res = pipe.extract(buf.getvalue())
    image_nodes = [el for el in res.elements if el.kind == "IMAGE"]
    assert len(image_nodes) == 1
    # Interior orange rectangle must NOT survive as a child contour inside IMAGE
    assert not any(
        el.id != image_nodes[0].id
        and 50 <= el.bounds.x <= 70
        and 50 <= el.bounds.y <= 70
        for el in res.elements
    )


def test_detect_monospace_font_no_hardcoded_ticker_allowlist() -> None:
    # Synthetic fixed-pitch patch (10 uniform glyph bars spaced by 10px)
    patch = np.full((20, 120, 3), 15, dtype=np.uint8)
    for idx in range(10):
        x = 6 + idx * 10
        patch[4:16, x : x + 6] = (240, 244, 248)
    bg = np.array([15, 15, 15], dtype=np.float32)

    # Arbitrary currency/unit letters NOT in the old hardcoded allowlist (e.g. 'JPY', 'CHF', 'NOK')
    assert detect_monospace_font(patch, bg, "12,450 JPY") == "JetBrains Mono"
    assert detect_monospace_font(patch, bg, "9,820.5 CHF") == "JetBrains Mono"
    assert detect_monospace_font(patch, bg, "const x = fn(a);") == "JetBrains Mono"


def test_semantic_planner_handles_pixel_coords_and_blocks_fullscreen_image() -> None:
    # Qwen2.5-VL outputs pixel coordinates in the downscaled 591x1280 image space
    # for a 780x1688 mobile screenshot; must scale properly instead of clamping to [0,0,1,1]!
    vlm_json = json.dumps(
        {
            "role": "ROOT",
            "name": "Root Canvas",
            "bbox": [0, 0, 591, 1280],
            "children": [
                {
                    "role": "IMAGE",
                    "name": "Product Hero",
                    "bbox": [0, 0, 591, 420],
                },
                {
                    "role": "IMAGE",
                    "name": "Accidental Fullscreen Image",
                    "bbox": [0, 0, 591, 1275],
                },
            ],
        }
    )
    plan = parse_semantic_plan_json(
        vlm_json,
        image_width=780,
        image_height=1688,
        sent_width=591,
        sent_height=1280,
    )
    assert plan is not None
    els = plan_to_elements(plan)
    assert len(els) == 2
    # Product Hero is ~32.8% of height -> stays IMAGE with accurate pixel height (~554px)
    assert els[0].kind == "IMAGE"
    assert 540.0 <= els[0].bounds.height <= 565.0
    # Accidental fullscreen IMAGE (>= 72% area) was automatically demoted to CONTAINER
    assert els[1].kind == "CONTAINER"


def test_photo_protection_never_wipes_out_fullscreen_or_text_heavy_regions() -> None:
    full_img = DetectedElement(
        id="bad-full-img",
        kind="IMAGE",
        bounds=BoundingBox(x=0, y=0, width=779, height=1687),
        confidence=0.9,
    )
    btn = DetectedElement(
        id="add-to-cart",
        kind="BUTTON",
        bounds=BoundingBox(x=200, y=1550, width=400, height=80),
        confidence=0.95,
    )
    ocr = [
        OCRRegion(text="Apex Zoom Running Shoe", bounds=BoundingBox(x=30, y=600, width=300, height=32), confidence=0.98),
        OCRRegion(text="$144.00", bounds=BoundingBox(x=30, y=680, width=120, height=28), confidence=0.98),
        OCRRegion(text="Add to Cart", bounds=BoundingBox(x=240, y=1575, width=200, height=28), confidence=0.98),
    ]
    out_els, out_ocr = apply_photo_protection(
        [full_img, btn],
        ocr,
        canvas_width=780,
        canvas_height=1688,
    )
    assert any(e.id == "add-to-cart" for e in out_els)
    assert len(out_ocr) == 3
    assert next(e for e in out_els if e.id == "bad-full-img").kind == "CONTAINER"


def test_photo_protection_deduplicates_nested_image_fragments() -> None:
    outer = DetectedElement(
        id="hero-photo",
        kind="IMAGE",
        bounds=BoundingBox(x=70, y=190, width=620, height=310),
        confidence=0.95,
    )
    inner_a = DetectedElement(
        id="frag-a",
        kind="IMAGE",
        bounds=BoundingBox(x=306, y=310, width=316, height=117),
        confidence=0.82,
    )
    inner_b = DetectedElement(
        id="frag-b",
        kind="IMAGE",
        bounds=BoundingBox(x=399, y=252, width=114, height=72),
        confidence=0.80,
    )
    out_els, _ = apply_photo_protection(
        [outer, inner_a, inner_b],
        [],
        canvas_width=780,
        canvas_height=1688,
    )
    assert [e.id for e in out_els] == ["hero-photo"]


def test_detect_full_bleed_surface_bands_recovers_split_page_sheets() -> None:
    from vision_pipeline.detector import detect_full_bleed_surface_bands

    # Light-gray top hero (#E3E5EA) + full-bleed white bottom sheet (#FFFFFF)
    img = Image.new("RGB", (400, 800), "#E3E5EA")
    ImageDraw.Draw(img).rounded_rectangle([0, 300, 400, 800], radius=24, fill="#FFFFFF")
    arr = np.asarray(img, dtype=np.uint8)

    bands = detect_full_bleed_surface_bands(arr, (227, 229, 234))
    assert len(bands) == 1
    assert bands[0].kind == "CONTAINER"
    assert bands[0].bounds.x == 0.0
    assert bands[0].bounds.width == 400.0
    assert 295.0 <= bands[0].bounds.y <= 325.0
    assert bands[0].bounds.height >= 470.0


def test_compact_inline_sparkline_classified_as_chart_at_high_dpi() -> None:
    from vision_pipeline.detector import _is_chart_region

    # 124x38 dark card sparkline with green zigzag curve (dpi_scale=1.8)
    img = Image.new("RGB", (124, 38), "#151926")
    draw = ImageDraw.Draw(img)
    pts = [(8, 30), (28, 22), (48, 26), (68, 14), (88, 18), (114, 8)]
    draw.line(pts, fill="#10B981", width=3)
    assert _is_chart_region(np.asarray(img, dtype=np.uint8), dpi_scale=1.8) is True
