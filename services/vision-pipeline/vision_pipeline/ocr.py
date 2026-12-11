from __future__ import annotations

import importlib.util
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
from PIL import Image

from vision_pipeline.models import BoundingBox, OCRRegion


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
    Extracts real text strings, tight bounding boxes, and confidence scores.
    """

    def __init__(self, client: Optional[Any] = None) -> None:
        self._client = client

    def _get_client(self) -> Any:
        if self._client is None:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

            self._client = RapidOCR()
        return self._client

    def extract_text(self, image: Image.Image) -> list[OCRRegion]:
        client = self._get_client()
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        raw_result, _elapse = client(arr)
        if not raw_result:
            return []

        regions: list[OCRRegion] = []
        for entry in raw_result:
            if not entry or len(entry) < 3:
                continue
            polygon, text, conf = entry[0], entry[1], entry[2]
            cleaned = str(text).strip()
            if not cleaned:
                continue

            xs = [float(pt[0]) for pt in polygon]
            ys = [float(pt[1]) for pt in polygon]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)

            regions.append(
                OCRRegion(
                    text=cleaned,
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
                        text=str(text),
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
