from __future__ import annotations

import os
from collections.abc import Sequence
from io import BytesIO
from typing import Optional

import numpy as np
from PIL import Image

from vision_pipeline.color_sampler import (
    sample_canvas_background,
    sample_region_colors,
    sample_text_typography,
)
from vision_pipeline.detector import (
    ElementDetector,
    OmniParserDetector,
    OpenCVContourDetector,
    _divider_overlaps_ocr_band,
    _estimate_dpi_scale,
    _is_circular_avatar,
)
from vision_pipeline.icon_matcher import match_lucide_icon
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
    containment_ratio,
)
from vision_pipeline.ocr import OCREngine, create_default_ocr_engine
from vision_pipeline.vectorizer import (
    _detect_horizontal_gridlines,
    vectorize_candlestick_chart,
    vectorize_chart,
    vectorize_donut_chart,
    vectorize_icon,
    vectorize_timeline_connector,
)

_TEXT_HEAVY_IMAGE_OCR_THRESHOLD = 3
_CHART_MAX_OCR_LABELS = 2


def _expand_box(box: BoundingBox, pad_x: float, pad_y: float) -> BoundingBox:
    return BoundingBox(
        x=max(0.0, box.x - pad_x),
        y=max(0.0, box.y - pad_y),
        width=box.width + 2.0 * pad_x,
        height=box.height + 2.0 * pad_y,
    )


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return 0x2E80 <= code <= 0x9FFF or 0xF900 <= code <= 0xFAFF


def _filter_icon_misread_ocr(
    ocr_regions: Sequence[OCRRegion],
    detected: Sequence[DetectedElement],
    img_height: int = 0,
) -> list[OCRRegion]:
    """
    Filter spurious OCR hallucinations that sit directly on top of UI graphics:
    1. 1-3 char CJK noise on predominantly ASCII UIs ('品', '日', '三》').
    2. 1-char arrow/symbol misreads (e.g. '7', 'K' for '↗') inside square icon buttons.
    3. Repeated-char icon noise ('00' on bar-chart tab icon, 'sss' on coffee steam).
    4. Short 1-2 char emblem text ('B') fully inside a small cropped IMAGE badge
       (which already renders the emblem in its cropped pixels).
    """
    if not ocr_regions:
        return []
    all_chars = [ch for r in ocr_regions for ch in r.text if not ch.isspace()]
    if not all_chars:
        return list(ocr_regions)
    ascii_ratio = sum(1 for ch in all_chars if ord(ch) < 128) / float(len(all_chars))

    icon_boxes = [el.bounds for el in detected if el.kind == "ICON"]
    small_badge_images = [
        el.bounds
        for el in detected
        if el.kind == "IMAGE"
        and max(el.bounds.width, el.bounds.height) <= 180.0
        and 0.75 <= (el.bounds.width / max(el.bounds.height, 1.0)) <= 1.35
    ]
    square_icon_buttons = [
        el.bounds
        for el in detected
        if el.kind in ("CONTAINER", "BUTTON", "ICON")
        and 40.0 <= el.bounds.width <= 200.0
        and 0.85 <= (el.bounds.width / max(el.bounds.height, 1.0)) <= 1.15
    ]

    _ARROW_MISREAD_CHARS = frozenset({"7", "K", "V", "/", "\\", "^", "v", "<", ">", "L", "J"})
    _REPEAT_NOISE_CHARS = frozenset({"0", "o", "s", "l", "i", "|"})

    filtered: list[OCRRegion] = []
    for reg in ocr_regions:
        stripped = reg.text.strip()
        # Drop emblem text inside cropped logo/avatar IMAGE badges (e.g. 'B' on BTC)
        if len(stripped) <= 2 and any(
            containment_ratio(reg.bounds, img_b) >= 0.85 for img_b in small_badge_images
        ):
            continue

        # Drop single-char arrow misreads ('7', 'K') or repeated-char steam/stroke
        # noise ('sss') centered inside a square icon button with no other text.
        is_repeat_noise = (
            2 <= len(stripped) <= 3
            and len(set(stripped.lower())) == 1
            and stripped.lower()[0] in _REPEAT_NOISE_CHARS
        )
        if (stripped in _ARROW_MISREAD_CHARS or is_repeat_noise) and any(
            containment_ratio(reg.bounds, btn_b) >= 0.85
            and _count_ocr_centers_inside(btn_b, ocr_regions) == 1
            for btn_b in square_icon_buttons
        ):
            continue

        # Drop repeated-zero/stroke hallucinations ('00' on Analytics bar-chart icon)
        # sitting in the bottom tab-bar icon strip directly above a tab label.
        if (
            is_repeat_noise
            and img_height > 0
            and reg.bounds.y >= img_height * 0.84
            and any(
                other is not reg
                and other.bounds.y > reg.bounds.y2
                and (other.bounds.y - reg.bounds.y2) <= reg.bounds.height * 2.5
                and min(reg.bounds.x2, other.bounds.x2)
                > max(reg.bounds.x, other.bounds.x)
                for other in ocr_regions
            )
        ):
            continue

        # Drop stray short CJK hallucinations ('品', '日', '三》') on overwhelmingly
        # ASCII/Latin UIs even when thin status-bar icons missed contour detection.
        has_cjk = any(_is_cjk_char(ch) for ch in stripped)
        if ascii_ratio >= 0.85 and len(stripped) <= 3 and has_cjk:
            continue

        # Drop 1-3 char pure punctuation/dot hallucinations (e.g. ".." on mobile
        # status-bar cellular signal bars) in the top status bar or overlapping icons.
        is_pure_punct = (
            1 <= len(stripped) <= 3
            and all(
                not ch.isalnum() and ch not in ("%", "$", "+", "-")
                for ch in stripped
            )
        )
        if is_pure_punct and img_height > 0 and reg.bounds.y < img_height * 0.065:
            continue

        if ascii_ratio >= 0.70 and icon_boxes:
            is_cjk_noise = len(stripped) <= 2 and has_cjk
            if is_cjk_noise or is_pure_punct:
                overlaps_icon = any(
                    compute_iou(reg.bounds, ib) >= 0.25
                    or containment_ratio(reg.bounds, _expand_box(ib, 3.0, 3.0)) >= 0.55
                    for ib in icon_boxes
                )
                if overlaps_icon:
                    continue
        filtered.append(reg)
    return filtered


def _has_dominant_ocr_label(
    box: BoundingBox,
    ocr_regions: Sequence[OCRRegion],
) -> bool:
    """Return True if an OCR text line inside `box` spans >= 30% of `box.width`."""
    if box.width <= 0:
        return False
    for reg in ocr_regions:
        cx = reg.bounds.x + reg.bounds.width / 2.0
        cy = reg.bounds.y + reg.bounds.height / 2.0
        if box.x < cx < box.x2 and box.y < cy < box.y2:
            if reg.bounds.width >= box.width * 0.30:
                return True
    return False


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


def _expand_chart_bounds_for_upper_gridlines(
    arr: np.ndarray,
    bounds: BoundingBox,
    chart_bg_rgb: tuple[int, int, int],
    ocr_regions: Sequence[OCRRegion],
    parent_containers: Sequence[BoundingBox],
) -> BoundingBox:
    """
    When a chart's Canny contour box tightly hugs the curve peak/trough,
    horizontal dashed/solid gridlines sitting *above* the curve peak or *below*
    the curve trough inside the same plot area can be clipped out. Probe both
    upper and lower bands (stopping cleanly before header/axis OCR text or
    enclosing card edges) and expand `bounds` to include all plot gridlines.
    """
    if bounds.width < 240.0 or bounds.height < 80.0:
        return bounds

    img_h, img_w = arr.shape[:2]
    x1 = max(0, int(round(bounds.x)))
    x2 = min(img_w, int(round(bounds.x2)))
    y_cur = max(0, int(round(bounds.y)))
    y_bot_cur = min(img_h, int(round(bounds.y2)))
    if x2 - x1 < 120:
        return bounds

    # 1. Probe upward band above `bounds.y`
    new_y = bounds.y
    if y_cur >= 24:
        y_ceil = max(0, y_cur - int(round(min(bounds.height * 0.65, 280.0))))
        for pb in parent_containers:
            if containment_ratio(bounds, pb) >= 0.85 and pb.area > bounds.area * 1.15:
                y_ceil = max(y_ceil, int(round(pb.y)) + 8)
        for reg in ocr_regions:
            if (
                reg.bounds.y2 <= bounds.y + 4.0
                and reg.bounds.y2 >= y_ceil
                and reg.bounds.x2 > bounds.x + bounds.width * 0.12
                and reg.bounds.x < bounds.x2 - bounds.width * 0.12
                and len(reg.text.strip()) >= 4
            ):
                y_ceil = max(y_ceil, int(round(reg.bounds.y2)) + 4)

        if y_cur - y_ceil >= 16:
            probe_y2 = min(img_h, y_cur + 16)
            probe = arr[y_ceil:probe_y2, x1:x2, :3].astype(np.float32)
            if probe.shape[0] >= 14 and probe.shape[1] >= 48:
                bg = np.array(chart_bg_rgb, dtype=np.float32)
                dist = np.linalg.norm(probe - bg, axis=2)
                chroma = np.max(probe, axis=2) - np.min(probe, axis=2)
                bg_chroma = float(np.max(bg) - np.min(bg))
                upper_lines = _detect_horizontal_gridlines(
                    probe, dist, chroma, bg_chroma, 0, y_ceil
                )
                above = [gy for gy, _, _ in upper_lines if gy < bounds.y - 6.0]
                if above:
                    cand_y = max(float(y_ceil), min(above) - 10.0)
                    if bounds.y - cand_y > 4.0:
                        new_y = cand_y

    # 2. Probe downward band below `bounds.y2` (e.g. bottom baseline dashed gridline)
    new_y2 = bounds.y2
    if img_h - y_bot_cur >= 20:
        y_floor = min(img_h, y_bot_cur + int(round(min(bounds.height * 0.35, 160.0))))
        for pb in parent_containers:
            if containment_ratio(bounds, pb) >= 0.85 and pb.area > bounds.area * 1.15:
                y_floor = min(y_floor, int(round(pb.y2)) - 8)
        for reg in ocr_regions:
            if (
                reg.bounds.y >= bounds.y2 - 4.0
                and reg.bounds.y <= y_floor
                and reg.bounds.x2 > bounds.x
                and reg.bounds.x < bounds.x2
            ):
                y_floor = min(y_floor, int(round(reg.bounds.y)) - 4)

        if y_floor - y_bot_cur >= 14:
            probe_y1 = max(0, y_bot_cur - 16)
            probe_dn = arr[probe_y1:y_floor, x1:x2, :3].astype(np.float32)
            if probe_dn.shape[0] >= 14 and probe_dn.shape[1] >= 48:
                bg = np.array(chart_bg_rgb, dtype=np.float32)
                dist = np.linalg.norm(probe_dn - bg, axis=2)
                chroma = np.max(probe_dn, axis=2) - np.min(probe_dn, axis=2)
                bg_chroma = float(np.max(bg) - np.min(bg))
                lower_lines = _detect_horizontal_gridlines(
                    probe_dn, dist, chroma, bg_chroma, 0, probe_y1
                )
                below = [gy for gy, _, _ in lower_lines if gy > bounds.y2 + 4.0]
                if below:
                    cand_y2 = min(float(y_floor), max(below) + 10.0)
                    if cand_y2 - bounds.y2 > 4.0:
                        new_y2 = cand_y2

    if new_y == bounds.y and new_y2 == bounds.y2:
        return bounds

    return BoundingBox(
        x=bounds.x,
        y=round(new_y, 2),
        width=bounds.width,
        height=round(max(bounds.height, new_y2 - new_y), 2),
    )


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
        if detector is not None:
            self.detector = detector
        elif os.environ.get("VISION_MODEL_PATH"):
            self.detector = OmniParserDetector(fallback_to_opencv=True)
        else:
            self.detector = OpenCVContourDetector()
        self.ocr_engine = ocr_engine or create_default_ocr_engine()
        self.nms_iou_threshold = nms_iou_threshold
        self.containment_threshold = containment_threshold

    def extract(self, image_bytes: bytes) -> VisionExtractionResult:
        if not image_bytes:
            raise ValueError("image_bytes must not be empty.")

        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        arr = np.asarray(image, dtype=np.uint8)
        width, height = image.size
        dpi_scale = _estimate_dpi_scale(width, height)
        canvas_bg = sample_canvas_background(image)
        canvas_bg_rgb = _hex_to_rgb(canvas_bg)

        raw_ocr_regions = self.ocr_engine.extract_text(image)
        if isinstance(self.detector, OpenCVContourDetector):
            detected = self.detector.detect(image, ocr_regions=raw_ocr_regions)
        else:
            detected = self.detector.detect(image)
        ocr_regions = _filter_icon_misread_ocr(
            raw_ocr_regions, detected, img_height=height
        )
        ocr_boxes = [reg.bounds for reg in ocr_regions]

        expanded_ocr = [
            _expand_box(
                reg.bounds,
                max(2.0, reg.bounds.height * 0.14),
                max(2.0, reg.bounds.height * 0.14),
            )
            for reg in ocr_regions
        ]

        # Reconcile CV detections against OCR regions:
        # 1. Drop glyph-as-ICON and word/digit-as-CONTAINER artifacts sitting
        #    inside an OCR text box (prevents hundreds of fake letter icons on
        #    high-DPI mobile screenshots and phantom boxes covering text).
        # 2. Demote CHART candidates containing >= 2 OCR labels (or a wide text
        #    label like a pill/KPI card) back to CONTAINER so cards/pills stay
        #    editable frames instead of jagged chart vectors.
        # 3. Demote text-heavy IMAGE candidates (>= 6 OCR regions) to CONTAINER.
        reconciled_detected: list[DetectedElement] = []
        for el in detected:
            is_divider = (
                el.kind == "CONTAINER"
                and (
                    (el.bounds.height <= 3.0 and el.bounds.width >= 60.0)
                    or (el.bounds.width <= 3.0 and el.bounds.height >= 60.0)
                )
            )
            if (
                is_divider
                and el.bounds.height <= 3.0
                and _divider_overlaps_ocr_band(
                    el.bounds.x,
                    el.bounds.y,
                    el.bounds.width,
                    el.bounds.height,
                    ocr_boxes,
                )
            ):
                continue
            if el.kind == "ICON":
                # Never drop verified parametric timeline connectors (conn-*)
                if el.id.startswith("conn-"):
                    reconciled_detected.append(el)
                    continue
                # If a pill/chip (e.g. "1D") was small enough to be classified
                # as ICON but strictly encloses a real multi-char OCR label,
                # promote it to BUTTON with a smooth pill radius. Never promote
                # a single-symbol glyph contour (e.g. 18x18 "+" inside "+ New Rule")!
                encloses_label = any(
                    len(reg.text.strip()) >= 2
                    and el.bounds.width >= 26.0 * dpi_scale
                    and el.bounds.height >= 18.0 * dpi_scale
                    and containment_ratio(reg.bounds, el.bounds) >= 0.80
                    and el.bounds.area >= reg.bounds.area * 1.8
                    for reg in ocr_regions
                )
                if encloses_label:
                    pill_r = el.corner_radius or round(
                        min(el.bounds.width, el.bounds.height) / 2.0, 2
                    )
                    reconciled_detected.append(
                        el.model_copy(update={"kind": "BUTTON", "corner_radius": pill_r})
                    )
                    continue
                if any(
                    containment_ratio(el.bounds, exp_box) >= 0.60
                    for exp_box in expanded_ocr
                ):
                    continue

            if el.kind == "CONTAINER" and not is_divider:
                if el.bounds.height <= 16.0 and any(
                    compute_iou(el.bounds, reg.bounds) >= 0.65
                    for reg in ocr_regions
                ):
                    continue
                is_text_artifact = any(
                    (
                        containment_ratio(el.bounds, exp_box) >= 0.65
                        and el.bounds.area <= reg.bounds.area * 1.45
                    )
                    or (
                        compute_iou(el.bounds, reg.bounds) >= 0.45
                        and el.bounds.height <= reg.bounds.height * 1.45
                    )
                    for reg, exp_box in zip(ocr_regions, expanded_ocr)
                )
                if is_text_artifact:
                    continue

            ocr_inside = _count_ocr_centers_inside(el.bounds, ocr_regions)
            is_parametric_chart = el.kind == "CHART" and (
                el.id.startswith("donut-") or el.id.startswith("candle-")
            )
            if el.kind == "CHART" and not is_parametric_chart and (
                ocr_inside >= _CHART_MAX_OCR_LABELS
                or _has_dominant_ocr_label(el.bounds, ocr_regions)
            ):
                reconciled_detected.append(el.model_copy(update={"kind": "CONTAINER"}))
            elif (
                el.kind == "IMAGE"
                and ocr_inside >= 1
                and (el.bounds.width / max(el.bounds.height, 1.0)) >= 1.35
                and el.bounds.height <= 90.0
            ):
                # Pill buttons containing a flag/icon + OCR label (e.g. "1D",
                # "USD", "EUR") stay editable BUTTON frames while their inner
                # circular flag stays a lossless IMAGE crop.
                reconciled_detected.append(el.model_copy(update={"kind": "BUTTON"}))
            elif (
                el.kind == "IMAGE"
                and ocr_inside >= _TEXT_HEAVY_IMAGE_OCR_THRESHOLD
            ):
                reconciled_detected.append(el.model_copy(update={"kind": "CONTAINER"}))
            else:
                reconciled_detected.append(el)

        # Merge adjacent/overlapping non-parametric CHART fragments (e.g. a
        # line/area chart sliced by horizontal gridlines or a centered tooltip)
        # into a single unified CHART plot region before pruning inner fragments.
        non_param_charts = [
            el
            for el in reconciled_detected
            if el.kind == "CHART"
            and not (el.id.startswith("donut-") or el.id.startswith("candle-"))
        ]
        if len(non_param_charts) >= 2:
            merge_pad = max(24.0, 28.0 * dpi_scale)
            visited_c = [False] * len(non_param_charts)
            merged_chart_elems: list[DetectedElement] = []
            for ci in range(len(non_param_charts)):
                if visited_c[ci]:
                    continue
                visited_c[ci] = True
                cluster = [non_param_charts[ci]]
                changed = True
                while changed:
                    changed = False
                    ux1 = min(c.bounds.x for c in cluster)
                    uy1 = min(c.bounds.y for c in cluster)
                    ux2 = max(c.bounds.x2 for c in cluster)
                    uy2 = max(c.bounds.y2 for c in cluster)
                    for cj, cand in enumerate(non_param_charts):
                        if visited_c[cj]:
                            continue
                        if (
                            cand.bounds.x <= ux2 + merge_pad
                            and cand.bounds.x2 >= ux1 - merge_pad
                            and cand.bounds.y <= uy2 + merge_pad
                            and cand.bounds.y2 >= uy1 - merge_pad
                        ):
                            visited_c[cj] = True
                            cluster.append(cand)
                            changed = True
                if len(cluster) == 1:
                    merged_chart_elems.append(cluster[0])
                else:
                    nx1 = min(c.bounds.x for c in cluster)
                    ny1 = min(c.bounds.y for c in cluster)
                    nx2 = max(c.bounds.x2 for c in cluster)
                    ny2 = max(c.bounds.y2 for c in cluster)
                    best = max(cluster, key=lambda c: c.bounds.area)
                    merged_chart_elems.append(
                        best.model_copy(
                            update={
                                "bounds": BoundingBox(
                                    x=round(nx1, 2),
                                    y=round(ny1, 2),
                                    width=round(max(1.0, nx2 - nx1), 2),
                                    height=round(max(1.0, ny2 - ny1), 2),
                                )
                            }
                        )
                    )
            non_param_ids = {el.id for el in non_param_charts}
            reconciled_detected = [
                el for el in reconciled_detected if el.id not in non_param_ids
            ] + merged_chart_elems

        # Drop stray non-text curve/area/candle/donut fragments sitting inside a
        # verified CHART, while preserving real chart tooltips that wrap OCR
        # labels (e.g. "Nov 16, 2026 / Revenue: $118,240" or "$148,920").
        chart_boxes = [el.bounds for el in reconciled_detected if el.kind == "CHART"]
        parametric_chart_boxes = [
            el.bounds
            for el in reconciled_detected
            if el.kind == "CHART"
            and (el.id.startswith("donut-") or el.id.startswith("candle-"))
        ]
        if chart_boxes:
            cleaned_detected: list[DetectedElement] = []
            for el in reconciled_detected:
                is_self_parametric = el.kind == "CHART" and (
                    el.id.startswith("donut-") or el.id.startswith("candle-")
                )
                ocr_inside_el = _count_ocr_centers_inside(el.bounds, ocr_regions)
                encloses_tooltip_ocr = (
                    (
                        1 <= ocr_inside_el <= 4
                        and el.bounds.width <= width * 0.35
                        and el.bounds.height <= height * 0.25
                    )
                    or any(
                        containment_ratio(reg.bounds, el.bounds) >= 0.72
                        and el.bounds.height >= reg.bounds.height * 1.15
                        and el.bounds.height <= reg.bounds.height * 2.5
                        and el.bounds.width <= reg.bounds.width * 2.2
                        for reg in ocr_regions
                    )
                )
                # Suppress shredded IMAGE/ICON/fake-CHART/sub-CONTAINER pieces inside
                # verified parametric donut or candlestick charts (OCR text stays intact!).
                if (
                    not is_self_parametric
                    and not encloses_tooltip_ocr
                    and parametric_chart_boxes
                    and el.kind in ("CONTAINER", "BUTTON", "INPUT", "IMAGE", "ICON", "CHART")
                    and any(
                        containment_ratio(el.bounds, pcb) >= 0.55
                        and el.bounds.area < pcb.area * 0.92
                        for pcb in parametric_chart_boxes
                    )
                ):
                    continue
                if (
                    el.kind in ("CONTAINER", "BUTTON", "INPUT", "ICON", "IMAGE")
                    and not encloses_tooltip_ocr
                    and any(
                        containment_ratio(el.bounds, cb) >= 0.65
                        and el.bounds.area < cb.area * 0.65
                        for cb in chart_boxes
                    )
                ):
                    continue
                cleaned_detected.append(el)
            reconciled_detected = cleaned_detected

        # Promote ONLY truly circular filled outer ICON badges enclosing a smaller
        # inner ICON (e.g. dark circular badges behind AWS Cloud & Blue Bottle Coffee)
        # into circular CONTAINER frames. Leave rounded-square / pentagon outline
        # icons (e.g. Markets nav icon, Backspace key) untouched as smooth vectors.
        icon_elements = [el for el in reconciled_detected if el.kind == "ICON"]
        if len(icon_elements) >= 2:
            promoted_detected: list[DetectedElement] = []
            for el in reconciled_detected:
                if (
                    el.kind == "ICON"
                    and not el.id.startswith("conn-")
                    and 0.85 <= (el.bounds.width / max(el.bounds.height, 1.0)) <= 1.18
                    and _is_circular_avatar(
                        arr,
                        int(round(el.bounds.x)),
                        int(round(el.bounds.y)),
                        max(1, int(round(el.bounds.width))),
                        max(1, int(round(el.bounds.height))),
                    )
                    and any(
                        other is not el
                        and not other.id.startswith("conn-")
                        and containment_ratio(other.bounds, el.bounds) >= 0.85
                        and el.bounds.area >= other.bounds.area * 2.5
                        and max(other.bounds.width, other.bounds.height)
                        <= min(el.bounds.width, el.bounds.height) * 0.68
                        for other in icon_elements
                    )
                ):
                    circ_r = round(min(el.bounds.width, el.bounds.height) / 2.0, 2)
                    promoted_detected.append(
                        el.model_copy(
                            update={"kind": "CONTAINER", "corner_radius": circ_r}
                        )
                    )
                else:
                    promoted_detected.append(el)
            reconciled_detected = promoted_detected

        # Drop mangled CONTAINER contours that overlap verified vertical timeline
        # connectors (conn-*) so the crisp parametric connector SVG renders cleanly.
        conn_boxes = [
            el.bounds
            for el in reconciled_detected
            if el.kind == "ICON" and el.id.startswith("conn-")
        ]
        if conn_boxes:
            reconciled_detected = [
                el
                for el in reconciled_detected
                if not (
                    el.kind in ("CONTAINER", "BUTTON")
                    and _count_ocr_centers_inside(el.bounds, ocr_regions) == 0
                    and any(
                        compute_iou(el.bounds, cb) >= 0.25
                        or containment_ratio(el.bounds, cb) >= 0.55
                        or containment_ratio(cb, el.bounds) >= 0.70
                        and el.bounds.area <= cb.area * 2.5
                        for cb in conn_boxes
                    )
                )
            ]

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

        # Drop stray empty square/clipped outline frames overlapping a circular
        # floating button/avatar (e.g. faint purple wireframe box behind Swap's
        # floating ↑↓ circle where the circle straddles two stacked cards).
        circular_nodes = [
            el
            for el in merged
            if el.kind in ("IMAGE", "BUTTON", "CONTAINER")
            and el.corner_radius is not None
            and el.corner_radius >= min(el.bounds.width, el.bounds.height) * 0.45
            and 0.8 <= (el.bounds.width / max(el.bounds.height, 1.0)) <= 1.25
        ]
        if circular_nodes:
            pruned_merged: list[DetectedElement] = []
            for el in merged:
                if (
                    el.kind == "CONTAINER"
                    and _count_ocr_centers_inside(el.bounds, ocr_regions) == 0
                    and any(
                        cn is not el
                        and (
                            (
                                containment_ratio(cn.bounds, el.bounds) >= 0.85
                                and el.bounds.area <= cn.bounds.area * 2.6
                            )
                            or (
                                containment_ratio(el.bounds, cn.bounds) >= 0.42
                                and el.bounds.area <= cn.bounds.area * 1.4
                            )
                        )
                        for cn in circular_nodes
                    )
                ):
                    continue
                pruned_merged.append(el)
            merged = pruned_merged

        # Re-unify shredded multi-color circular flags/emblems (e.g. US flag
        # shattered by horizontal stripes inside a currency selector pill 'USD')
        # into a single clean circular IMAGE crop.
        flag_drop_ids: set[str] = set()
        flag_add: list[DetectedElement] = []
        flag_idx = 0
        for pill in merged:
            if pill.kind not in ("BUTTON", "INPUT", "CONTAINER"):
                continue
            pw, ph = pill.bounds.width, pill.bounds.height
            if not (24.0 * dpi_scale <= ph <= 90.0 * dpi_scale and 1.8 <= (pw / max(ph, 1.0)) <= 5.0):
                continue
            if _count_ocr_centers_inside(pill.bounds, ocr_regions) != 1:
                continue
            left_slot = BoundingBox(
                x=pill.bounds.x,
                y=pill.bounds.y,
                width=min(pw * 0.42, ph * 1.15),
                height=ph,
            )
            slot_frags = [
                el
                for el in merged
                if el is not pill
                and el.kind in ("CONTAINER", "ICON", "BUTTON")
                and containment_ratio(el.bounds, left_slot) >= 0.80
            ]
            if len(slot_frags) < 2:
                continue
            fx1 = min(f.bounds.x for f in slot_frags)
            fy1 = min(f.bounds.y for f in slot_frags)
            fx2 = max(f.bounds.x2 for f in slot_frags)
            fy2 = max(f.bounds.y2 for f in slot_frags)
            fw, fh = fx2 - fx1, fy2 - fy1
            if not (
                ph * 0.45 <= fw <= ph * 0.92
                and ph * 0.45 <= fh <= ph * 0.92
                and 0.72 <= (fw / max(fh, 1.0)) <= 1.38
            ):
                continue
            fpatch = _crop_patch(arr, BoundingBox(x=fx1, y=fy1, width=fw, height=fh))
            if fpatch.size == 0:
                continue
            flat = fpatch.astype(np.float32).reshape(-1, 3)
            centered = flat - np.mean(flat, axis=0, keepdims=True)
            cov = (centered.T @ centered) / max(float(flat.shape[0]), 1.0)
            sec_std = float(np.sqrt(max(0.0, float(np.linalg.eigvalsh(cov)[1]))))
            if sec_std >= 14.0:
                diam = round(max(fw, fh), 2)
                cx_f = 0.5 * (fx1 + fx2)
                cy_f = 0.5 * (fy1 + fy2)
                for f in slot_frags:
                    flag_drop_ids.add(f.id)
                flag_add.append(
                    DetectedElement(
                        id=f"flag-img-{flag_idx}",
                        kind="IMAGE",
                        bounds=BoundingBox(
                            x=round(cx_f - diam / 2.0, 2),
                            y=round(cy_f - diam / 2.0, 2),
                            width=diam,
                            height=diam,
                        ),
                        confidence=0.90,
                        corner_radius=round(diam / 2.0, 2),
                    )
                )
                flag_idx += 1
        if flag_drop_ids:
            merged = [el for el in merged if el.id not in flag_drop_ids] + flag_add

        # Identify toggle switches (pill track + circular thumb, zero OCR text)
        # so we strip spurious antialiased border edges and center thumbs cleanly.
        toggle_track_ids: set[str] = set()
        toggle_thumb_updates: dict[str, BoundingBox] = {}
        toggle_drop_ids: set[str] = set()
        for track in merged:
            if track.kind not in ("BUTTON", "CONTAINER"):
                continue
            tw, th = track.bounds.width, track.bounds.height
            if not (16.0 * dpi_scale <= th <= 44.0 * dpi_scale and 1.45 <= (tw / max(th, 1.0)) <= 2.35):
                continue
            if _count_ocr_centers_inside(track.bounds, ocr_regions) > 0:
                continue
            if track.corner_radius is None or track.corner_radius < th * 0.35:
                continue
            inner_cands = [
                el
                for el in merged
                if el is not track
                and el.kind in ("CONTAINER", "BUTTON", "ICON")
                and containment_ratio(el.bounds, track.bounds) >= 0.80
                and 0.78 <= (el.bounds.width / max(el.bounds.height, 1.0)) <= 1.28
                and th * 0.55 <= el.bounds.height <= th * 0.98
            ]
            if not inner_cands:
                continue
            # Pick the cleanest circular thumb and drop duplicate inner fragments
            thumb = max(inner_cands, key=lambda c: c.bounds.area)
            toggle_track_ids.add(track.id)
            for extra in merged:
                if (
                    extra is not track
                    and extra is not thumb
                    and extra.kind in ("CONTAINER", "BUTTON", "ICON")
                    and containment_ratio(extra.bounds, track.bounds) >= 0.75
                ):
                    toggle_drop_ids.add(extra.id)
            inset = max(2.0, round((th - thumb.bounds.height) / 2.0, 1))
            inset = max(2.0, min(inset, th * 0.16))
            diam = round(max(8.0, th - 2.0 * inset), 2)
            # Snap thumb cleanly to left (OFF) or right (ON) side of pill track
            thumb_cx = thumb.bounds.x + thumb.bounds.width / 2.0
            track_cx = track.bounds.x + tw / 2.0
            new_tx = (
                round(track.bounds.x2 - inset - diam, 2)
                if thumb_cx >= track_cx
                else round(track.bounds.x + inset, 2)
            )
            new_ty = round(track.bounds.y + inset, 2)
            toggle_thumb_updates[thumb.id] = BoundingBox(
                x=new_tx, y=new_ty, width=diam, height=diam
            )
        if toggle_drop_ids:
            merged = [el for el in merged if el.id not in toggle_drop_ids]

        colored: list[DetectedElement] = []
        for el in merged:
            if el.kind == "TEXT":
                sampled, weight_hint, family_hint, styled_runs, size_hint = (
                    sample_text_typography(
                        image, el.bounds, el.text or "", full_arr=arr
                    )
                )
                colored.append(
                    el.model_copy(
                        update={
                            "colors": sampled,
                            "stroke_hex": None,
                            "font_size_hint": size_hint,
                            "font_weight_hint": weight_hint,
                            "font_family_hint": family_hint,
                            "styled_runs": styled_runs,
                        }
                    )
                )
                continue

            is_circular = (
                el.corner_radius is not None
                and el.corner_radius >= min(el.bounds.width, el.bounds.height) * 0.45
                and 0.8 <= (el.bounds.width / max(el.bounds.height, 1.0)) <= 1.25
            )
            detect_effects = el.kind in ("CONTAINER", "BUTTON", "INPUT") and not el.id.startswith("pane-")
            enclosed_children = (
                [
                    other.bounds
                    for other in merged
                    if other is not el
                    and other.bounds.area < el.bounds.area * 0.88
                    and containment_ratio(other.bounds, el.bounds) >= 0.70
                ]
                if (el.kind == "CONTAINER" and el.bounds.width >= 100.0 and el.bounds.height >= 60.0)
                else []
            )
            sampled = sample_region_colors(
                image,
                el.bounds,
                is_circular=is_circular,
                detect_effects=detect_effects,
                full_arr=arr,
                child_boxes=enclosed_children,
            )
            stroke = el.stroke_hex or (
                sampled.stroke_hex
                if sampled.stroke_hex and sampled.stroke_hex != sampled.background_hex
                else None
            )
            updates: dict[str, object] = {
                "colors": sampled,
                "stroke_hex": stroke,
            }

            if el.id in toggle_track_ids:
                updates["stroke_hex"] = None
                updates["corner_radius"] = round(el.bounds.height / 2.0, 2)
                updates["colors"] = sampled.model_copy(update={"stroke_hex": None})
            elif el.id in toggle_thumb_updates:
                new_tb = toggle_thumb_updates[el.id]
                updates["kind"] = "CONTAINER"
                updates["bounds"] = new_tb
                updates["corner_radius"] = round(new_tb.height / 2.0, 2)
                updates["stroke_hex"] = None
                updates["colors"] = sampled.model_copy(update={"stroke_hex": None})

            if el.kind == "ICON" and el.id not in toggle_thumb_updates:
                patch = _crop_patch(arr, el.bounds)
                ext_bg_rgb = _sample_exterior_bg_rgb(arr, el.bounds, canvas_bg_rgb)
                if el.id.startswith("conn-"):
                    cvec = vectorize_timeline_connector(patch, ext_bg_rgb)
                    if cvec is not None:
                        svg_markup, fg_hex = cvec
                        updates["svg_path"] = svg_markup
                        updates["colors"] = sampled.model_copy(
                            update={"foreground_hex": fg_hex}
                        )
                else:
                    matched = match_lucide_icon(patch, ext_bg_rgb)
                    if matched is not None:
                        updates["svg_path"] = matched.svg_markup
                        updates["icon_name"] = matched.icon_name
                        updates["colors"] = sampled.model_copy(
                            update={"foreground_hex": matched.foreground_hex}
                        )
                    else:
                        vec = vectorize_icon(patch, ext_bg_rgb)
                        if vec is not None:
                            svg_markup, fg_hex = vec
                            updates["svg_path"] = svg_markup
                            updates["colors"] = sampled.model_copy(
                                update={"foreground_hex": fg_hex}
                            )
            elif el.kind == "CHART":
                patch = _crop_patch(arr, el.bounds)
                if el.id.startswith("donut-"):
                    corners = np.array(
                        [patch[0, 0], patch[0, -1], patch[-1, 0], patch[-1, -1]],
                        dtype=np.float32,
                    )
                    med = np.median(corners, axis=0)
                    chart_bg_rgb = (
                        int(round(med[0])),
                        int(round(med[1])),
                        int(round(med[2])),
                    )
                    chart_svg = vectorize_donut_chart(patch, chart_bg_rgb)
                elif el.id.startswith("candle-"):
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
                    local_ocr_masks: list[tuple[int, int, int, int]] = []
                    bx1 = int(round(el.bounds.x))
                    by1 = int(round(el.bounds.y))
                    for reg in ocr_regions:
                        if (
                            el.bounds.x < reg.bounds.x2
                            and reg.bounds.x < el.bounds.x2
                            and el.bounds.y < reg.bounds.y2
                            and reg.bounds.y < el.bounds.y2
                        ):
                            pad_m = 3
                            local_ocr_masks.append(
                                (
                                    int(round(reg.bounds.x)) - bx1 - pad_m,
                                    int(round(reg.bounds.y)) - by1 - pad_m,
                                    int(round(reg.bounds.x2)) - bx1 + pad_m,
                                    int(round(reg.bounds.y2)) - by1 + pad_m,
                                )
                            )
                    chart_svg = vectorize_candlestick_chart(
                        patch,
                        chart_bg_rgb,
                        mask_boxes=local_ocr_masks,
                        dpi_scale=dpi_scale,
                    )
                else:
                    # Sample chart background from the exterior ring / top-left
                    # surface instead of the whole chart median (which gets
                    # polluted by translucent green/blue area fills).
                    chart_bg_rgb = _sample_exterior_bg_rgb(
                        arr, el.bounds, canvas_bg_rgb
                    )
                    parent_container_boxes = [
                        other.bounds
                        for other in merged
                        if other is not el and other.kind == "CONTAINER"
                    ]
                    expanded_bounds = _expand_chart_bounds_for_upper_gridlines(
                        arr, el.bounds, chart_bg_rgb, ocr_regions, parent_container_boxes
                    )
                    if expanded_bounds != el.bounds:
                        updates["bounds"] = expanded_bounds
                        patch = _crop_patch(arr, expanded_bounds)
                    else:
                        expanded_bounds = el.bounds
                    # Mask any OCR text boxes and floating tooltip cards intersecting
                    # this chart patch so labels/tooltips are not traced into the curve.
                    local_ocr_masks = []
                    bx1 = int(round(expanded_bounds.x))
                    by1 = int(round(expanded_bounds.y))
                    for reg in ocr_regions:
                        if compute_iou(expanded_bounds, reg.bounds) > 0.0 or (
                            expanded_bounds.x < reg.bounds.x2
                            and reg.bounds.x < expanded_bounds.x2
                            and expanded_bounds.y < reg.bounds.y2
                            and reg.bounds.y < expanded_bounds.y2
                        ):
                            pad_m = 3
                            local_ocr_masks.append(
                                (
                                    int(round(reg.bounds.x)) - bx1 - pad_m,
                                    int(round(reg.bounds.y)) - by1 - pad_m,
                                    int(round(reg.bounds.x2)) - bx1 + pad_m,
                                    int(round(reg.bounds.y2)) - by1 + pad_m,
                                )
                            )
                    for other in merged:
                        if (
                            other is not el
                            and other.kind in ("CONTAINER", "BUTTON")
                            and other.bounds.area < expanded_bounds.area * 0.45
                            and containment_ratio(other.bounds, expanded_bounds) >= 0.50
                            and _count_ocr_centers_inside(other.bounds, ocr_regions) >= 1
                        ):
                            pad_t = 2
                            local_ocr_masks.append(
                                (
                                    int(round(other.bounds.x)) - bx1 - pad_t,
                                    int(round(other.bounds.y)) - by1 - pad_t,
                                    int(round(other.bounds.x2)) - bx1 + pad_t,
                                    int(round(other.bounds.y2)) - by1 + pad_t,
                                )
                            )
                    chart_svg = vectorize_chart(
                        patch, chart_bg_rgb, mask_boxes=local_ocr_masks
                    )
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
