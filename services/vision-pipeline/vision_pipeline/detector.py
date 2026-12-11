from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import deque
from typing import Optional

import numpy as np
from PIL import Image

from vision_pipeline.models import BoundingBox, DetectedElement, ElementKind


class ElementDetector(ABC):
    @abstractmethod
    def detect(self, image: Image.Image) -> list[DetectedElement]:
        """Detect UI elements in the given PIL RGB image."""


def _is_high_variance_visual(patch: np.ndarray) -> bool:
    """
    Detect real photos and avatars by checking interior color variance, edge
    density, and multi-color richness (distinct quantized RGB buckets), so
    flat/2-color UI cards and line charts are excluded.
    """
    h, w, _ = patch.shape
    if h < 48 or w < 48:
        return False
    inner = patch[4:-4, 4:-4, :].astype(np.float32)
    if inner.size == 0:
        return False
    color_std = float(np.mean(np.std(inner.reshape(-1, 3), axis=0)))
    dx = np.max(np.abs(np.diff(inner, axis=1)), axis=2)
    dy = np.max(np.abs(np.diff(inner, axis=0)), axis=2)
    edge_density = float(np.mean(dx > 20.0) + np.mean(dy > 20.0)) / 2.0
    if not (color_std >= 38.0 and edge_density >= 0.08):
        return False

    # Require rich color diversity typical of real photos/avatars rather than
    # 2-3 color UI cards or flat illustrations.
    quantized = (inner.reshape(-1, 3) // 16).astype(np.int32)
    packed = quantized[:, 0] * 256 + quantized[:, 1] * 16 + quantized[:, 2]
    unique_buckets = int(np.unique(packed).size)
    return unique_buckets >= 24


def _is_circular_avatar(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> bool:
    """
    Detect circular avatars: square-ish IMAGE boxes whose 4 corners all match
    the surrounding exterior background while differing from the interior center.
    """
    if w < 24 or h < 24:
        return False
    aspect = w / max(float(h), 1.0)
    if not (0.8 <= aspect <= 1.25):
        return False

    img_h, img_w = arr.shape[:2]
    corners = np.array(
        [
            arr[y, x],
            arr[y, min(img_w - 1, x + w - 1)],
            arr[min(img_h - 1, y + h - 1), x],
            arr[min(img_h - 1, y + h - 1), min(img_w - 1, x + w - 1)],
        ],
        dtype=np.float32,
    )
    corner_med = np.median(corners, axis=0)
    if float(np.max(np.linalg.norm(corners - corner_med, axis=1))) > 18.0:
        return False

    # If exterior pixels exist just outside the box, verify corners match exterior
    ext_samples: list[np.ndarray] = []
    if x > 0:
        ext_samples.append(arr[y, x - 1].astype(np.float32))
    if y > 0:
        ext_samples.append(arr[y - 1, x].astype(np.float32))
    if x + w < img_w:
        ext_samples.append(arr[y, x + w].astype(np.float32))
    if y + h < img_h:
        ext_samples.append(arr[y + h, x].astype(np.float32))
    if ext_samples:
        ext_med = np.median(np.stack(ext_samples, axis=0), axis=0)
        if float(np.linalg.norm(corner_med - ext_med)) > 20.0:
            return False

    center_px = arr[y + h // 2, x + w // 2].astype(np.float32)
    return float(np.linalg.norm(center_px - corner_med)) >= 20.0


def _is_chart_region(patch: np.ndarray) -> bool:
    """
    Detect dark-mode or light-mode line/area charts and sparklines whose
    interior is mostly uniform background with a foreground/accent curve
    spanning horizontally with non-trivial vertical variation.
    """
    h, w, _ = patch.shape
    if w < 100 or h < 56:
        return False
    inner = patch[6:-6, 6:-6, :].astype(np.float32)
    inner_h, inner_w, _ = inner.shape
    if inner_h < 20 or inner_w < 40:
        return False

    # Background baseline via per-channel median of the interior
    bg_median = np.median(inner.reshape(-1, 3), axis=0)
    dist = np.max(np.abs(inner - bg_median), axis=2)
    chroma = np.max(inner, axis=2) - np.min(inner, axis=2)

    # Require pixels to depart from the background median so tinted solid dark
    # cards (e.g. #0F172A with chroma ~27) do not self-trigger as foreground.
    active = (dist >= 22.0) | ((dist >= 10.0) & (chroma >= 24.0))
    ratio = float(np.mean(active))
    if not (0.015 <= ratio <= 0.55):
        return False

    # Horizontal span: active foreground pixels appear across >= 35% of columns
    col_coverage = float(np.mean(np.any(active, axis=0)))
    if col_coverage < 0.35:
        return False

    # Vertical variation: std of active pixel y-coordinates >= height * 0.08
    ys, _ = np.nonzero(active)
    if ys.size < 16:
        return False
    y_std = float(np.std(ys.astype(np.float32)))
    if y_std < float(h) * 0.08:
        return False

    return True


def _estimate_corner_radius(
    arr: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> float:
    """
    Estimate approximate corner radius by inspecting how far along the top-left
    diagonal pixels match the exterior corner pixel instead of the interior fill.
    """
    if w < 16 or h < 16:
        return 0.0
    max_r = min(24, w // 4, h // 4)
    corner_px = arr[y, x].astype(np.float32)
    inner_px = arr[y + max_r, x + max_r].astype(np.float32)
    if float(np.linalg.norm(corner_px - inner_px)) < 12.0:
        return 0.0

    # Walk diagonal from (x, y) inward until pixel departs from exterior corner color
    diag_steps = 0
    for d in range(1, max_r):
        px = arr[y + d, x + d].astype(np.float32)
        if float(np.linalg.norm(px - corner_px)) < 12.0:
            diag_steps += 1
        else:
            break

    if diag_steps <= 0:
        return 0.0
    # For a circle of radius r, diagonal distance from corner to arc is r * (1 - 1/sqrt(2)) ≈ 0.293 * r
    estimated = diag_steps / 0.293
    return float(min(max_r, round(estimated / 2.0) * 2.0))


def _classify_box(
    width: float,
    height: float,
    canvas_area: float,
    patch: np.ndarray,
) -> ElementKind:
    area = width * height
    aspect = width / max(height, 1.0)

    if width <= 48 and height <= 48 and 0.6 <= aspect <= 1.65:
        return "ICON"
    if (
        area < canvas_area * 0.6
        and width >= 100
        and height >= 56
        and _is_chart_region(patch)
    ):
        return "CHART"
    if 24 <= height <= 64 and aspect >= 1.8 and area < canvas_area * 0.25:
        return "BUTTON"
    if _is_high_variance_visual(patch) and area < canvas_area * 0.6:
        return "IMAGE"
    return "CONTAINER"


def _extract_boxes_opencv(arr: np.ndarray) -> list[tuple[int, int, int, int]]:
    import cv2  # type: ignore[import-not-found]

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    # Low Canny thresholds catch subtle light-gray card borders (#E2E8F0 on #F8FAFC)
    edges = cv2.Canny(gray, 15, 50)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        peri = cv2.arcLength(contour, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        x, y, w, h = cv2.boundingRect(approx)
        boxes.append((int(x), int(y), int(w), int(h)))
    return boxes


def _extract_boxes_numpy(arr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """
    Pure-NumPy 8-connected edge component extractor used as a deterministic
    CPU fallback when OpenCV is not installed. Threshold > 10 catches subtle
    light-gray card borders (e.g., #E2E8F0 on #F8FAFC).
    """
    h, w, _ = arr.shape
    farr = arr.astype(np.int16)

    edge_mask = np.zeros((h, w), dtype=bool)
    dx = np.max(np.abs(farr[:, 1:, :] - farr[:, :-1, :]), axis=2)
    dy = np.max(np.abs(farr[1:, :, :] - farr[:-1, :, :]), axis=2)
    edge_mask[:, 1:] |= dx > 10
    edge_mask[1:, :] |= dy > 10

    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(edge_mask)
    boxes: list[tuple[int, int, int, int]] = []

    neighbors = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        visited[start_y, start_x] = True
        queue: deque[tuple[int, int]] = deque([(start_y, start_x)])
        min_x = max_x = start_x
        min_y = max_y = start_y

        while queue:
            cy, cx = queue.popleft()
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy

            for dy_off, dx_off in neighbors:
                ny, nx = cy + dy_off, cx + dx_off
                if 0 <= ny < h and 0 <= nx < w and edge_mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        boxes.append((min_x, min_y, max_x - min_x + 1, max_y - min_y + 1))

    return boxes


class OpenCVContourDetector(ElementDetector):
    """
    Deterministic UI contour detector that works offline/CPU-only and in CI.
    Uses OpenCV Canny + morphological closing + approxPolyDP when installed,
    falling back to pure-NumPy edge-component analysis otherwise.
    """

    def __init__(
        self,
        min_width: int = 16,
        min_height: int = 16,
        max_canvas_coverage: float = 0.96,
    ) -> None:
        self.min_width = min_width
        self.min_height = min_height
        self.max_canvas_coverage = max_canvas_coverage

    def detect(self, image: Image.Image) -> list[DetectedElement]:
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        img_h, img_w, _ = arr.shape
        canvas_area = float(img_w * img_h)

        try:
            raw_boxes = _extract_boxes_opencv(arr)
        except ImportError:
            raw_boxes = _extract_boxes_numpy(arr)

        elements: list[DetectedElement] = []
        seen_boxes: set[tuple[int, int, int, int]] = set()

        for idx, (x, y, w, h) in enumerate(
            sorted(raw_boxes, key=lambda b: (b[1], b[0], -b[2] * b[3]))
        ):
            if w < self.min_width or h < self.min_height:
                continue
            if (w * h) / max(canvas_area, 1.0) >= self.max_canvas_coverage:
                continue

            key = (x, y, w, h)
            if key in seen_boxes:
                continue
            seen_boxes.add(key)

            patch = arr[y : y + h, x : x + w]
            kind = _classify_box(float(w), float(h), canvas_area, patch)
            if kind == "IMAGE" and _is_circular_avatar(arr, x, y, w, h):
                radius = float(min(w, h)) / 2.0
            else:
                radius = _estimate_corner_radius(arr, x, y, w, h)

            elements.append(
                DetectedElement(
                    id=f"det-{idx}",
                    kind=kind,
                    bounds=BoundingBox(
                        x=float(x),
                        y=float(y),
                        width=float(w),
                        height=float(h),
                    ),
                    confidence=0.85,
                    corner_radius=radius if radius > 0 else None,
                )
            )

        return elements


class OmniParserDetector(ElementDetector):
    """
    Adapter ready to load YOLO/OmniParser weights when VISION_MODEL_PATH is set.
    Optionally falls back to OpenCVContourDetector when model weights are absent.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        fallback_to_opencv: bool = True,
    ) -> None:
        self.model_path = model_path or os.environ.get("VISION_MODEL_PATH")
        self.fallback_to_opencv = fallback_to_opencv
        self._model = None
        self._fallback = OpenCVContourDetector()

    def _load_model(self):
        if self._model is not None:
            return self._model
        if not self.model_path:
            raise RuntimeError(
                "VISION_MODEL_PATH is not configured for OmniParserDetector."
            )
        from ultralytics import YOLO  # type: ignore[import-not-found]

        self._model = YOLO(self.model_path)
        return self._model

    def detect(self, image: Image.Image) -> list[DetectedElement]:
        if not self.model_path:
            if self.fallback_to_opencv:
                return self._fallback.detect(image)
            raise RuntimeError(
                "VISION_MODEL_PATH is not configured for OmniParserDetector."
            )

        model = self._load_model()
        predictions = model.predict(image, verbose=False)
        elements: list[DetectedElement] = []

        for result in predictions:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                elements.append(
                    DetectedElement(
                        id=f"omni-{idx}",
                        kind="CONTAINER",
                        bounds=BoundingBox(
                            x=float(x1),
                            y=float(y1),
                            width=max(0.0, float(x2 - x1)),
                            height=max(0.0, float(y2 - y1)),
                        ),
                        confidence=min(1.0, max(0.0, conf)),
                    )
                )

        return elements
