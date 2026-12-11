from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from typing import Optional

import numpy as np
from PIL import Image

from vision_pipeline.color_sampler import (
    sample_canvas_background,
    sample_region_colors,
    sample_text_appearance,
)
from vision_pipeline.detector import ElementDetector, OpenCVContourDetector
from vision_pipeline.models import (
    BoundingBox,
    DetectedElement,
    OCRRegion,
    VisionExtractionResult,
)
from vision_pipeline.nms import (
    build_containment_tree,
    class_aware_nms,
    compute_iou,
)
from vision_pipeline.ocr import OCREngine, create_default_ocr_engine
from vision_pipeline.vectorizer import vectorize_chart, vectorize_icon

_TEXT_HEAVY_IMAGE_OCR_THRESHOLD = 6


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    cleaned = hex_color.lstrip("#")
    return (
        int(cleaned[0:2], 16),
        int(cleaned[2:4], 16),
        int(cleaned[4:6], 16),
    )


def _crop_patch(arr: np.ndarray, bounds: BoundingBox) -> np.ndarray:
    img_h, img_w = arr.shape[:2]
    x1 = max(0, min(img_w - 1, int(round(bounds.x))))
    y1 = max(0, min(img_h - 1, int(round(bounds.y))))
    x2 = max(x1 + 1, min(img_w, int(round(bounds.x2))))
    y2 = max(y1 + 1, min(img_h, int(round(bounds.y2))))
    return arr[y1:y2, x1:x2]


def _sample_exterior_bg_rgb(
    arr: np.ndarray,
    bounds: BoundingBox,
    fallback_rgb: tuple[int, int, int],
) -> tuple[int, int, int]:
    """
    Sample a 2px ring just outside `bounds` so solid icons and hollow icons
    both compare against their true surrounding surface color.
    """
    img_h, img_w = arr.shape[:2]
    x1 = max(0, int(round(bounds.x)))
    y1 = max(0, int(round(bounds.y)))
    x2 = min(img_w, int(round(bounds.x2)))
    y2 = min(img_h, int(round(bounds.y2)))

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
    if not non_empty:
        return fallback_rgb
    med = np.median(np.concatenate(non_empty, axis=0), axis=0)
    return (int(round(med[0])), int(round(med[1])), int(round(med[2])))


def _count_ocr_centers_inside(
    box: BoundingBox,
    ocr_regions: Sequence[OCRRegion],
) -> int:
    count = 0
    for region in ocr_regions:
        cx = region.bounds.x + region.bounds.width / 2.0
        cy = region.bounds.y + region.bounds.height / 2.0
        if box.x < cx < box.x2 and box.y < cy < box.y2:
            count += 1
    return count


class VisionPipeline:
    """
    End-to-end screenshot extraction orchestrator:
    image decoding -> element detection -> OCR -> class-aware NMS ->
    color & stroke sampling -> spatial containment hierarchy.
    """

    def __init__(
        self,
        detector: Optional[ElementDetector] = None,
        ocr_engine: Optional[OCREngine] = None,
        nms_iou_threshold: float = 0.5,
        containment_threshold: float = 0.85,
    ) -> None:
        self.detector = detector or OpenCVContourDetector()
        self.ocr_engine = ocr_engine or create_default_ocr_engine()
        self.nms_iou_threshold = nms_iou_threshold
        self.containment_threshold = containment_threshold

    def extract(self, image_bytes: bytes) -> VisionExtractionResult:
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        arr = np.asarray(image, dtype=np.uint8)
        width, height = image.size
        canvas_bg = sample_canvas_background(image)
        canvas_bg_rgb = _hex_to_rgb(canvas_bg)

        detected = self.detector.detect(image)
        ocr_regions = self.ocr_engine.extract_text(image)

        # Guard against turning text-heavy cards/tables into IMAGE or CHART nodes:
        # demote boxes containing a dense grid of OCR text back to CONTAINER
        # so all inner text remains editable. Also drop thin bar primitives that
        # directly coincide with an OCR text line.
        reconciled_detected: list[DetectedElement] = []
        for el in detected:
            if (
                el.kind == "CONTAINER"
                and el.bounds.height <= 16.0
                and any(
                    compute_iou(el.bounds, reg.bounds) >= 0.65
                    for reg in ocr_regions
                )
            ):
                continue
            if (
                el.kind in ("IMAGE", "CHART")
                and _count_ocr_centers_inside(el.bounds, ocr_regions)
                >= _TEXT_HEAVY_IMAGE_OCR_THRESHOLD
            ):
                reconciled_detected.append(el.model_copy(update={"kind": "CONTAINER"}))
            else:
                reconciled_detected.append(el)

        ocr_elements = [
            DetectedElement(
                id=f"ocr-{idx}",
                kind="TEXT",
                bounds=region.bounds,
                confidence=region.confidence,
                text=region.text,
            )
            for idx, region in enumerate(ocr_regions)
        ]

        merged = class_aware_nms(
            [*reconciled_detected, *ocr_elements],
            iou_threshold=self.nms_iou_threshold,
        )

        colored: list[DetectedElement] = []
        for el in merged:
            if el.kind == "TEXT":
                sampled, weight_hint = sample_text_appearance(image, el.bounds)
                colored.append(
                    el.model_copy(
                        update={
                            "colors": sampled,
                            "stroke_hex": None,
                            "font_weight_hint": weight_hint,
                        }
                    )
                )
                continue

            sampled = sample_region_colors(image, el.bounds)
            stroke = el.stroke_hex or (
                sampled.stroke_hex
                if sampled.stroke_hex and sampled.stroke_hex != sampled.background_hex
                else None
            )
            updates: dict[str, object] = {
                "colors": sampled,
                "stroke_hex": stroke,
            }

            if el.kind == "ICON":
                patch = _crop_patch(arr, el.bounds)
                ext_bg_rgb = _sample_exterior_bg_rgb(arr, el.bounds, canvas_bg_rgb)
                vec = vectorize_icon(patch, ext_bg_rgb)
                if vec is not None:
                    svg_markup, fg_hex = vec
                    updates["svg_path"] = svg_markup
                    updates["colors"] = sampled.model_copy(
                        update={"foreground_hex": fg_hex}
                    )
            elif el.kind == "CHART":
                patch = _crop_patch(arr, el.bounds)
                inner = (
                    patch[6:-6, 6:-6]
                    if patch.shape[0] > 16 and patch.shape[1] > 16
                    else patch
                )
                med = np.median(inner.reshape(-1, 3), axis=0)
                chart_bg_rgb = (
                    int(round(med[0])),
                    int(round(med[1])),
                    int(round(med[2])),
                )
                chart_svg = vectorize_chart(patch, chart_bg_rgb)
                if chart_svg is not None:
                    updates["svg_path"] = chart_svg
                else:
                    updates["kind"] = "CONTAINER"

            colored.append(el.model_copy(update=updates))

        hierarchy, root_ids = build_containment_tree(
            colored,
            containment_threshold=self.containment_threshold,
        )

        return VisionExtractionResult(
            image_width=width,
            image_height=height,
            canvas_background_hex=canvas_bg,
            elements=hierarchy,
            ocr_regions=ocr_regions,
            root_element_ids=root_ids,
        )
