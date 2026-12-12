from __future__ import annotations

import importlib.util
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
from PIL import Image

from vision_pipeline.models import BoundingBox, OCRRegion
from vision_pipeline.nms import compute_iou, containment_ratio, intersection_area

# Brand/tech all-caps suffixes that should stay glued to a preceding lowercase word
# (e.g. "PulseAI", "DesignUI", "GraphDB").
_PRESERVED_CAPS_SUFFIXES = (
    "AI",
    "UI",
    "UX",
    "IO",
    "OS",
    "DB",
    "HQ",
    "ID",
    "ML",
    "TV",
    "VR",
    "AR",
    "API",
    "SDK",
    "CLI",
    "SQL",
    "CSS",
    "SVG",
    "PDF",
    "CSV",
    "PNG",
    "JPG",
)

# Short units / timeframe / ordinal suffixes that should stay glued to digits
# (e.g. "142ms", "1D", "1W", "3M", "24h", "2x", "1st", "30px").
_PRESERVED_DIGIT_UNITS = (
    "ms",
    "us",
    "ns",
    "px",
    "pt",
    "em",
    "rem",
    "vh",
    "vw",
    "kb",
    "mb",
    "gb",
    "tb",
    "KB",
    "MB",
    "GB",
    "TB",
    "st",
    "nd",
    "rd",
    "th",
    "hr",
    "hrs",
    "min",
    "sec",
    "s",
    "m",
    "h",
    "d",
    "w",
    "y",
    "k",
    "x",
    "D",
    "W",
    "M",
    "Y",
    "H",
    "K",
    "B",
    "T",
)

_RE_LOWER_TO_UPPER = re.compile(
    r"([a-z])(?!(?:" + "|".join(_PRESERVED_CAPS_SUFFIXES) + r")\b)([A-Z])"
)
_RE_ACRONYM_TO_WORD = re.compile(r"([A-Z]{2,})([A-Z][a-z]+)")
_RE_WORD_TO_DIGIT = re.compile(r"([A-Za-z]{2,})(\d)")
_RE_DIGIT_TO_WORD = re.compile(
    r"(\d)(?!(?:" + "|".join(_PRESERVED_DIGIT_UNITS) + r")\b)([A-Z][a-z]+|[a-z]{3,})"
)
_RE_AMP_LEFT = re.compile(r"([A-Za-z]{2,})&([A-Za-z])")
_RE_AMP_RIGHT = re.compile(r"([A-Za-z])&([A-Za-z]{2,})")
_RE_COMMA_LETTER = re.compile(r",([A-Za-z])")
_RE_PERIOD_SENTENCE = re.compile(r"(?<=[a-z])\.([A-Z])")
_RE_MULTI_SPACE = re.compile(r"\s{2,}")


def _normalize_ocr_spacing(text: str) -> str:
    """
    Deterministically restore whitespace dropped by RapidOCR at clear word
    boundaries (camelCase merges, letter<->digit boundaries, glued '&', and
    missing spaces after ',' or sentence-ending '.') while preserving brands
    ('PulseAI'), tickers ('NVDA', 'BTC'), timeframes ('1D', '3M'), units
    ('142ms', '24h'), currency ('$128,450'), and decimals ('4.82%').
    """
    if not text:
        return ""
    s = text.strip()
    if not s:
        return ""

    # 1. Glued ampersand between multi-letter words ("Revenue&Growth" -> "Revenue & Growth"),
    #    leaving short abbreviations like "S&P" untouched.
    s = _RE_AMP_LEFT.sub(r"\1 & \2", s)
    s = _RE_AMP_RIGHT.sub(r"\1 & \2", s)

    # 2. Missing space after comma before a letter ("back,Alex" -> "back, Alex")
    #    and after a sentence period ("Alex.Here" -> "Alex. Here").
    s = _RE_COMMA_LETTER.sub(r", \1", s)
    s = _RE_PERIOD_SENTENCE.sub(r". \1", s)

    # 3. Acronym followed by capitalized word ("USDValue" -> "USD Value")
    s = _RE_ACRONYM_TO_WORD.sub(r"\1 \2", s)

    # 4. Lowercase -> uppercase word boundary ("TotalPortfolioValue" -> "Total Portfolio Value"),
    #    preserving common brand suffixes like "AI" ("PulseAI").
    s = _RE_LOWER_TO_UPPER.sub(r"\1 \2", s)

    # 5. Letter <-> digit transitions ("Last30Days" -> "Last 30 Days"),
    #    preserving short units/timeframes ("142ms", "1D", "3M", "24h").
    s = _RE_WORD_TO_DIGIT.sub(r"\1 \2", s)
    s = _RE_DIGIT_TO_WORD.sub(r"\1 \2", s)

    return _RE_MULTI_SPACE.sub(" ", s).strip()


def _deduplicate_ocr_regions(
    regions: Sequence[OCRRegion],
    iou_threshold: float = 0.5,
) -> list[OCRRegion]:
    """
    Deduplicate overlapping OCR detections from full-image + tiled passes.
    For boxes overlapping at IoU >= `iou_threshold` (or redundant clipped tile
    substrings contained >= 85% inside a fuller match), keep the higher-confidence
    / longer-text match.
    """
    if len(regions) <= 1:
        return list(regions)

    def _quality_score(r: OCRRegion) -> float:
        return r.confidence + min(0.20, len(r.text) * 0.008)

    ordered = sorted(
        regions,
        key=lambda r: (
            -_quality_score(r),
            -r.confidence,
            -len(r.text),
            -r.bounds.area,
            r.bounds.y,
            r.bounds.x,
        ),
    )

    kept: list[OCRRegion] = []
    for candidate in ordered:
        is_dup = False
        cand_lower = candidate.text.lower()
        for existing in kept:
            if compute_iou(candidate.bounds, existing.bounds) >= iou_threshold:
                is_dup = True
                break
            # Drop partial tile-edge fragments strictly contained inside a
            # kept region whose text already subsumes the fragment.
            if (
                containment_ratio(candidate.bounds, existing.bounds) >= 0.85
                and cand_lower in existing.text.lower()
            ):
                is_dup = True
                break
            # Drop conflicting overlapping tile reads on the same text line
            # (e.g. "Swan" overlapping "Swap", or "Searchmetrics," inside
            # "QSearch metrics, projects..").
            inter = intersection_area(candidate.bounds, existing.bounds)
            min_area = min(candidate.bounds.area, existing.bounds.area)
            if min_area > 0.0 and (inter / min_area) >= 0.65:
                y_ov = min(candidate.bounds.y2, existing.bounds.y2) - max(
                    candidate.bounds.y, existing.bounds.y
                )
                min_h = min(candidate.bounds.height, existing.bounds.height)
                if min_h > 0.0 and (y_ov / min_h) >= 0.60:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(candidate)

    kept.sort(key=lambda r: (r.bounds.y, r.bounds.x, -r.bounds.area))
    return kept


class OCREngine(ABC):
    @abstractmethod
    def extract_text(self, image: Image.Image) -> list[OCRRegion]:
        """Extract text regions with bounding boxes and confidences from an image."""


class NoOpOCR(OCREngine):
    """Zero-cost OCR fallback when local OCR is disabled or unavailable."""

    def extract_text(self, image: Image.Image) -> list[OCRRegion]:
        return []


class MockOCREngine(OCREngine):
    """Deterministic OCR engine for unit and integration tests."""

    def __init__(self, regions: Sequence[OCRRegion] = ()) -> None:
        self._regions = list(regions)

    def extract_text(self, image: Image.Image) -> list[OCRRegion]:
        return [region.model_copy(deep=True) for region in self._regions]


class RapidOCREngine(OCREngine):
    """
    100% local CPU OCR engine backed by `rapidocr-onnxruntime` (lazy-imported).
    Runs a tuned full-image pass plus an upscaled 2x2 overlapping tiled pass on
    wide/high-res screenshots so small 11px-14px desktop labels are preserved,
    then deduplicates overlapping detections and normalizes dropped whitespace.
    """

    def __init__(
        self,
        client: Optional[Any] = None,
        *,
        det_box_thresh: float = 0.35,
        det_unclip_ratio: float = 1.8,
        det_thresh: float = 0.25,
        tile_threshold: int = 1000,
        tile_scale: float = 1.5,
        tile_overlap: float = 0.10,
        dedup_iou_threshold: float = 0.5,
    ) -> None:
        self._client = client
        self.det_box_thresh = det_box_thresh
        self.det_unclip_ratio = det_unclip_ratio
        self.det_thresh = det_thresh
        self.tile_threshold = tile_threshold
        self.tile_scale = tile_scale
        self.tile_overlap = tile_overlap
        self.dedup_iou_threshold = dedup_iou_threshold

    def _get_client(self) -> Any:
        if self._client is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            try:
                self._client = RapidOCR(
                    det_box_thresh=self.det_box_thresh,
                    det_unclip_ratio=self.det_unclip_ratio,
                    det_thresh=self.det_thresh,
                )
            except TypeError:
                self._client = RapidOCR()
        return self._client

    def _run_client_on_array(
        self,
        client: Any,
        arr: np.ndarray,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
    ) -> list[OCRRegion]:
        raw_result, _elapse = client(arr)
        if not raw_result:
            return []

        regions: list[OCRRegion] = []
        for entry in raw_result:
            if not entry or len(entry) < 3:
                continue
            polygon, text, conf = entry[0], entry[1], entry[2]
            cleaned = _normalize_ocr_spacing(str(text))
            if not cleaned:
                continue

            xs = [offset_x + float(pt[0]) / scale_x for pt in polygon]
            ys = [offset_y + float(pt[1]) / scale_y for pt in polygon]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)

            regions.append(
                OCRRegion(
                    text=cleaned,
                    bounds=BoundingBox(
                        x=round(x1, 2),
                        y=round(y1, 2),
                        width=round(max(0.0, x2 - x1), 2),
                        height=round(max(0.0, y2 - y1), 2),
                    ),
                    confidence=min(1.0, max(0.0, float(conf))),
                )
            )

        return regions

    def extract_text(self, image: Image.Image) -> list[OCRRegion]:
        client = self._get_client()
        rgb_img = image.convert("RGB")
        width, height = rgb_img.size

        full_arr = np.asarray(rgb_img, dtype=np.uint8)
        all_regions = self._run_client_on_array(client, full_arr)

        if max(width, height) >= self.tile_threshold and self.tile_scale > 1.0:
            half_w = width // 2
            half_h = height // 2
            ov_x = max(16, int(round(width * self.tile_overlap)))
            ov_y = max(16, int(round(height * self.tile_overlap)))

            x_ranges = [
                (0, min(width, half_w + ov_x)),
                (max(0, half_w - ov_x), width),
            ]
            y_ranges = [
                (0, min(height, half_h + ov_y)),
                (max(0, half_h - ov_y), height),
            ]

            for ty1, ty2 in y_ranges:
                for tx1, tx2 in x_ranges:
                    tile_w = tx2 - tx1
                    tile_h = ty2 - ty1
                    if tile_w < 16 or tile_h < 16:
                        continue
                    tile = rgb_img.crop((tx1, ty1, tx2, ty2))
                    scaled_w = max(1, int(round(tile_w * self.tile_scale)))
                    scaled_h = max(1, int(round(tile_h * self.tile_scale)))
                    upscaled = tile.resize(
                        (scaled_w, scaled_h), Image.Resampling.BICUBIC
                    )
                    tile_arr = np.asarray(upscaled, dtype=np.uint8)
                    tile_regions = self._run_client_on_array(
                        client,
                        tile_arr,
                        offset_x=float(tx1),
                        offset_y=float(ty1),
                        scale_x=scaled_w / float(tile_w),
                        scale_y=scaled_h / float(tile_h),
                    )
                    all_regions.extend(tile_regions)

        return _deduplicate_ocr_regions(
            all_regions, iou_threshold=self.dedup_iou_threshold
        )


class PaddleOCRAdapter(OCREngine):
    """
    Lazy-imported PaddleOCR adapter so CI and CPU-only environments do not
    require PaddleOCR / GPU dependencies at import time.
    """

    def __init__(self, lang: str = "en", use_angle_cls: bool = True) -> None:
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._client = None

    def _get_client(self):
        if self._client is None:
            from paddleocr import PaddleOCR  # type: ignore[import-not-found]

            self._client = PaddleOCR(
                use_angle_cls=self.use_angle_cls,
                lang=self.lang,
                show_log=False,
            )
        return self._client

    def extract_text(self, image: Image.Image) -> list[OCRRegion]:
        client = self._get_client()
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        raw_result = client.ocr(arr, cls=self.use_angle_cls) or []

        regions: list[OCRRegion] = []
        for page in raw_result:
            if not page:
                continue
            for line in page:
                polygon, (text, conf) = line
                xs = [float(pt[0]) for pt in polygon]
                ys = [float(pt[1]) for pt in polygon]
                x1, x2 = min(xs), max(xs)
                y1, y2 = min(ys), max(ys)
                regions.append(
                    OCRRegion(
                        text=_normalize_ocr_spacing(str(text)),
                        bounds=BoundingBox(
                            x=x1,
                            y=y1,
                            width=max(0.0, x2 - x1),
                            height=max(0.0, y2 - y1),
                        ),
                        confidence=min(1.0, max(0.0, float(conf))),
                    )
                )

        return regions


def create_default_ocr_engine() -> OCREngine:
    """
    Automatically select RapidOCREngine when `SNAPFIGMA_ENABLE_LOCAL_OCR` is
    enabled (default: true) and `rapidocr_onnxruntime` is installed; otherwise
    fall back to NoOpOCR for fast/offline unit tests.
    """
    enabled = os.environ.get("SNAPFIGMA_ENABLE_LOCAL_OCR", "true").strip().lower()
    if enabled in ("1", "true", "yes", "on"):
        if importlib.util.find_spec("rapidocr_onnxruntime") is not None:
            return RapidOCREngine()
    return NoOpOCR()
