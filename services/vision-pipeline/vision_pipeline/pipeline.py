from __future__ import annotations

from collections.abc import Sequence
from io import BytesIO
from typing import Optional

from PIL import Image

from vision_pipeline.color_sampler import (
    sample_canvas_background,
    sample_region_colors,
)
from vision_pipeline.detector import ElementDetector, OpenCVContourDetector
from vision_pipeline.models import (
    BoundingBox,
    DetectedElement,
    OCRRegion,
    VisionExtractionResult,
)
from vision_pipeline.nms import build_containment_tree, class_aware_nms
from vision_pipeline.ocr import OCREngine, create_default_ocr_engine

_TEXT_HEAVY_IMAGE_OCR_THRESHOLD = 6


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
        width, height = image.size
        canvas_bg = sample_canvas_background(image)

        detected = self.detector.detect(image)
        ocr_regions = self.ocr_engine.extract_text(image)

        # Guard against turning text-heavy cards/tables into IMAGE nodes:
        # demote IMAGE boxes containing a dense grid of OCR text back to CONTAINER
        # so all inner text remains editable.
        reconciled_detected: list[DetectedElement] = []
        for el in detected:
            if (
                el.kind == "IMAGE"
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
            sampled = sample_region_colors(image, el.bounds)
            stroke = el.stroke_hex or (
                sampled.stroke_hex
                if sampled.stroke_hex and sampled.stroke_hex != sampled.background_hex
                else None
            )
            colored.append(
                el.model_copy(
                    update={
                        "colors": sampled,
                        "stroke_hex": stroke,
                    }
                )
            )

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
