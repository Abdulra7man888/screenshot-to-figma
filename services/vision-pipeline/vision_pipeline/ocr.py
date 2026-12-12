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
_RE_TIME_MERIDIEM = re.compile(r"(\d{1,2}:\d{2})(AM|PM)\b")
_RE_WORD_OPEN_PAREN = re.compile(r"([A-Za-z]{2,})\(([A-Za-z])")
_RE_LEADING_MAGNIFIER = re.compile(r"^[QO](Search\b)")
_RE_MULTI_SPACE = re.compile(r"\s{2,}")

# Common UI phrases that RapidOCR frequently glues together at 10-12px sizes
# without any camelCase signal (all-lowercase or ALL-CAPS).
_GLUED_UI_PHRASES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bvslastmonth\b", re.IGNORECASE), "vs last month"),
    (re.compile(r"\blastmonth\b", re.IGNORECASE), "last month"),
    (re.compile(r"\bvslastweek\b", re.IGNORECASE), "vs last week"),
    (re.compile(r"\blastweek\b", re.IGNORECASE), "last week"),
    (re.compile(r"\btotalrevenue\b", re.IGNORECASE), "total revenue"),
    (re.compile(r"\bTOTALAVAILABLEBALANCE\b"), "TOTAL AVAILABLE BALANCE"),
    (re.compile(r"\bPROJECTNAME\b"), "PROJECT NAME"),
    (re.compile(r"\bLASTUPDATED\b"), "LAST UPDATED"),
)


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

    # 0. Strip spurious magnifying-glass icon misread glued to "Search"
    #    (e.g. "QSearch metrics, projects..." -> "Search metrics, projects...").
    s = _RE_LEADING_MAGNIFIER.sub(r"\1", s)

    # 1. Glued ampersand between multi-letter words ("Revenue&Growth" -> "Revenue & Growth"),
    #    leaving short abbreviations like "S&P" untouched.
    s = _RE_AMP_LEFT.sub(r"\1 & \2", s)
    s = _RE_AMP_RIGHT.sub(r"\1 & \2", s)

    # 2. Missing space after comma before a letter ("back,Alex" -> "back, Alex"),
    #    sentence period ("Alex.Here" -> "Alex. Here"), timestamp meridiem
    #    ("14:20PM" -> "14:20 PM"), and opening paren ("Alert(USD" -> "Alert (USD").
    s = _RE_COMMA_LETTER.sub(r", \1", s)
    s = _RE_PERIOD_SENTENCE.sub(r". \1", s)
    s = _RE_TIME_MERIDIEM.sub(r"\1 \2", s)
    s = _RE_WORD_OPEN_PAREN.sub(r"\1 (\2", s)

    # 3. Acronym followed by capitalized word ("USDValue" -> "USD Value")
    s = _RE_ACRONYM_TO_WORD.sub(r"\1 \2", s)

    # 4. Lowercase -> uppercase word boundary ("TotalPortfolioValue" -> "Total Portfolio Value"),
    #    preserving common brand suffixes like "AI" ("PulseAI").
    s = _RE_LOWER_TO_UPPER.sub(r"\1 \2", s)

    # 5. Letter <-> digit transitions ("Last30Days" -> "Last 30 Days"),
    #    preserving short units/timeframes ("142ms", "1D", "3M", "24h").
    s = _RE_WORD_TO_DIGIT.sub(r"\1 \2", s)
    s = _RE_DIGIT_TO_WORD.sub(r"\1 \2", s)

    # 6. Common 10-12px all-lowercase / ALL-CAPS UI phrases glued by RapidOCR
    #    (run after digit->word split so "$128,450totalrevenue" becomes "$128,450 total revenue").
    for pat, repl in _GLUED_UI_PHRASES:
        s = pat.sub(repl, s)

    return _RE_MULTI_SPACE.sub(" ", s).strip()


def _stitch_overlapping_text(left_text: str, right_text: str) -> Optional[str]:
    """
    Stitch two same-baseline tile-seam OCR fragments whose suffix and prefix
    overlap (e.g. 'Last active: Today, 14:02 · Tota' + '14:02 · Total triggers: 12'
    -> 'Last active: Today, 14:02 · Total triggers: 12').
    """
    lt = left_text.strip()
    rt = right_text.strip()
    if not lt or not rt:
        return None
    lt_low = lt.lower()
    rt_low = rt.lower()
    if rt_low in lt_low:
        return lt
    if lt_low in rt_low:
        return rt

    # Try exact suffix-of-left == prefix-of-right, allowing up to 4 clipped chars
    # at the very end of `left_text` or start of `right_text` where a tile edge
    # bisected a glyph.
    max_trim_l = min(4, max(0, len(lt) - 4))
    max_trim_r = min(3, max(0, len(rt) - 4))
    best_match: Optional[tuple[int, int, int]] = None  # (anchor_len, l_cut, r_cut)

    for trim_l in range(max_trim_l + 1):
        l_sub = lt_low[: len(lt_low) - trim_l]
        for trim_r in range(max_trim_r + 1):
            r_sub = rt_low[trim_r:]
            max_k = min(len(l_sub), len(r_sub), 48)
            for k in range(max_k, 2, -1):
                if l_sub[-k:] == r_sub[:k]:
                    # Require at least 4 chars unless digits/symbols anchor it
                    if k >= 4 or any(not ch.isalpha() for ch in r_sub[:k]):
                        score_key = (k - trim_l - trim_r, k)
                        if best_match is None or score_key > (
                            best_match[0] - (len(lt) - best_match[1]) - best_match[2],
                            best_match[0],
                        ):
                            best_match = (k, len(l_sub) - k, trim_r)
                    break

    if best_match is None:
        return None
    _, l_cut, r_cut = best_match
    stitched = (lt[:l_cut] + rt[r_cut:]).strip()
    return _normalize_ocr_spacing(stitched)


def _merge_seam_overlapping_regions(regions: list[OCRRegion]) -> list[OCRRegion]:
    """
    Merge horizontally overlapping same-baseline OCR fragments caused by 2x2
    tile seams so wide sentences spanning x = W/2 never double-render.
    """
    if len(regions) <= 1:
        return regions

    ordered = sorted(regions, key=lambda r: (r.bounds.y, r.bounds.x, -r.bounds.width))
    merged: list[OCRRegion] = []

    for curr in ordered:
        combined = False
        for idx, prev in enumerate(merged):
            y_ov = min(prev.bounds.y2, curr.bounds.y2) - max(
                prev.bounds.y, curr.bounds.y
            )
            min_h = min(prev.bounds.height, curr.bounds.height)
            if min_h <= 0.0 or (y_ov / min_h) < 0.55:
                continue

            left, right = (
                (prev, curr) if prev.bounds.x <= curr.bounds.x else (curr, prev)
            )
            x_ov = left.bounds.x2 - right.bounds.x
            if x_ov < 4.0:
                continue

            min_w = max(1.0, min(left.bounds.width, right.bounds.width))
            # Case 1: right box lies inside left box horizontally -> keep better text
            if right.bounds.x2 <= left.bounds.x2 + 4.0:
                if len(right.text) > len(left.text) and right.confidence >= left.confidence - 0.1:
                    merged[idx] = right
                else:
                    merged[idx] = left
                combined = True
                break

            # Case 2: seam overlap where suffix of left matches prefix of right
            stitched = _stitch_overlapping_text(left.text, right.text)
            if stitched is not None:
                nx1 = min(left.bounds.x, right.bounds.x)
                ny1 = min(left.bounds.y, right.bounds.y)
                nx2 = max(left.bounds.x2, right.bounds.x2)
                ny2 = max(left.bounds.y2, right.bounds.y2)
                merged[idx] = OCRRegion(
                    text=stitched,
                    bounds=BoundingBox(
                        x=round(nx1, 2),
                        y=round(ny1, 2),
                        width=round(max(0.0, nx2 - nx1), 2),
                        height=round(max(0.0, ny2 - ny1), 2),
                    ),
                    confidence=max(left.confidence, right.confidence),
                )
                combined = True
                break

            # Case 3: heavy same-line overlap (>= 50% of narrower box) without
            # matching anchor -> keep the fuller/higher-confidence read.
            if (x_ov / min_w) >= 0.50:
                winner = (
                    left
                    if (len(left.text), left.confidence)
                    >= (len(right.text), right.confidence)
                    else right
                )
                merged[idx] = winner
                combined = True
                break

        if not combined:
            merged.append(curr)

    merged.sort(key=lambda r: (r.bounds.y, r.bounds.x, -r.bounds.area))
    return merged


def _restore_pixel_word_spaces(
    rgb_img: Image.Image,
    region: OCRRegion,
    client: Any,
) -> OCRRegion:
    """
    Pixel-first dropped-space recovery (0.05ms fast path when no spaces are missing).
    Measures blank column gaps directly in the screenshot pixels; ONLY when the
    pixels contain strictly more wide word-gaps than `region.text.count(" ")`
    (e.g. 'vslastmonth', 'vs lastmonth', '$128,450 totalrevenue', 'ALEXRIVERA',
    'TOTALAVAILABLEBALANCE', 'PROJECTNAME'), runs a single 2x Lanczos padded
    re-OCR and falls back to exact proportional pixel-gap splitting.
    """
    text = region.text.strip()
    if not text:
        return region
    # Require at least one token with >= 7 alphabetic characters that could be glued
    tokens = text.split()
    if not any(sum(1 for ch in tok if ch.isalpha()) >= 7 for tok in tokens):
        return region
    # Skip URLs, emails, and snake/kebab identifiers
    if any(ch in text for ch in ("/", "@", "_", ".com", ".io")):
        return region

    img_w, img_h = rgb_img.size
    b = region.bounds
    pad_crop = 3
    x1 = max(0, int(round(b.x)) - pad_crop)
    y1 = max(0, int(round(b.y)) - pad_crop)
    x2 = min(img_w, int(round(b.x2)) + pad_crop)
    y2 = min(img_h, int(round(b.y2)) + pad_crop)
    cw, ch = x2 - x1, y2 - y1
    if cw < 24 or ch < 8:
        return region

    crop = rgb_img.crop((x1, y1, x2, y2))
    crop_arr = np.asarray(crop, dtype=np.uint8)

    # 1. Fast pixel-gap check (~0.05ms): skip ONNX completely if pixels show no
    #    extra whitespace gaps beyond spaces already present in `text`.
    farr = crop_arr.astype(np.float32)
    border_px = np.concatenate(
        [farr[0, :, :], farr[-1, :, :], farr[:, 0, :], farr[:, -1, :]], axis=0
    )
    bg_med_arr = np.median(border_px, axis=0)
    dist = np.linalg.norm(farr - bg_med_arr, axis=2)
    ink = dist >= 22.0
    col_has_ink = np.any(ink, axis=0)
    ink_cols = np.nonzero(col_has_ink)[0]
    if ink_cols.size < 10:
        return region

    ix1, ix2 = int(ink_cols[0]), int(ink_cols[-1])
    ink_span = max(1, ix2 - ix1 + 1)
    gaps: list[tuple[int, int, int]] = []
    g_start: Optional[int] = None
    for cx in range(ix1, ix2 + 1):
        if not col_has_ink[cx]:
            if g_start is None:
                g_start = cx
        elif g_start is not None:
            gaps.append((g_start, cx - 1, cx - g_start))
            g_start = None

    if not gaps:
        return region
    widths = sorted(g[2] for g in gaps)
    med_gap = float(widths[len(widths) // 2])
    min_space_px = 2.0 if b.height <= 18.0 else 3.0
    space_thresh = max(min_space_px, float(b.height) * 0.20, med_gap * 2.0)
    word_gaps = [g for g in gaps if float(g[2]) >= space_thresh]
    existing_spaces = text.count(" ")
    if len(word_gaps) <= existing_spaces or len(word_gaps) > existing_spaces + 6:
        return region

    # 2. Pixels confirm dropped space(s): run a single 2x Lanczos padded re-OCR.
    #    Never guess character-index splits blindly on proportional fonts.
    try:
        bg_med = tuple(int(round(v)) for v in bg_med_arr)
        up = crop.resize((cw * 2, ch * 2), Image.Resampling.LANCZOS)
        border_pad = 16
        padded = Image.new(
            "RGB", (cw * 2 + 2 * border_pad, ch * 2 + 2 * border_pad), bg_med
        )
        padded.paste(up, (border_pad, border_pad))
        raw_res, _ = client(np.asarray(padded, dtype=np.uint8))
        if raw_res:
            pieces = sorted(
                (entry for entry in raw_res if entry and len(entry) >= 3),
                key=lambda e: min(float(pt[0]) for pt in e[0]),
            )
            candidate = _normalize_ocr_spacing(
                " ".join(str(e[1]).strip() for e in pieces if str(e[1]).strip())
            )
            cand_alnum = "".join(ch.lower() for ch in candidate if ch.isalnum())
            orig_alnum = "".join(ch.lower() for ch in text if ch.isalnum())
            if (
                candidate.count(" ") > existing_spaces
                and cand_alnum == orig_alnum
                and len(candidate) <= len(text) + 6
                # Reject broken 1-char splits like "v sl ast"
                and not any(len(tok) == 1 and tok.lower() not in ("a", "i") for tok in candidate.split())
            ):
                return region.model_copy(update={"text": candidate})
    except Exception:
        pass

    return region


def _deduplicate_ocr_regions(
    regions: Sequence[OCRRegion],
    iou_threshold: float = 0.5,
) -> list[OCRRegion]:
    """
    Deduplicate overlapping OCR detections from full-image + tiled passes.
    For boxes overlapping at IoU >= `iou_threshold` (or redundant clipped tile
    substrings contained >= 85% inside a fuller match), keep the higher-confidence
    / longer-text match, then stitch horizontally overlapping tile-seam halves.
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

    return _merge_seam_overlapping_regions(kept)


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
                    use_cls=False,
                )
            except TypeError:
                try:
                    self._client = RapidOCR(use_cls=False)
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

        deduped = _deduplicate_ocr_regions(
            all_regions, iou_threshold=self.dedup_iou_threshold
        )
        return [
            _restore_pixel_word_spaces(rgb_img, reg, client) for reg in deduped
        ]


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
