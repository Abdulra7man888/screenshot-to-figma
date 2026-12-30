from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2  # type: ignore[import-not-found]
import numpy as np

from vision_pipeline.color_sampler import rgb_to_hex
from vision_pipeline.runtime import resolve_device

# Curated crisp 24x24 Lucide-style stroke SVG path primitives.
# Each entry maps canonical Lucide icon name -> list of SVG primitives
# (rendered with stroke="{color}" stroke-width="2" stroke-linecap="round"
# stroke-linejoin="round" fill="none") AND a list of OpenCV drawing commands
# on a 24x24 grid so template rasterization needs zero external SVG engines.
_ICON_SVG_BODIES: dict[str, str] = {
    "arrow-left": '<path d="M19 12H5"/><path d="M12 19l-7-7 7-7"/>',
    "arrow-right": '<path d="M5 12h14"/><path d="M12 5l7 7-7 7"/>',
    "arrow-up-right": '<path d="M7 17L17 7"/><path d="M7 7h10v10"/>',
    "arrow-down-left": '<path d="M17 7L7 17"/><path d="M17 17H7V7"/>',
    "arrow-left-right": (
        '<path d="M17 2l4 4-4 4"/><path d="M3 6h18"/>'
        '<path d="M7 22l-4-4 4-4"/><path d="M21 18H3"/>'
    ),
    "plus": '<path d="M12 5v14"/><path d="M5 12h14"/>',
    "x": '<path d="M18 6L6 18"/><path d="M6 6l12 12"/>',
    "check": '<path d="M20 6L9 17l-5-5"/>',
    "chevron-down": '<path d="M6 9l6 6 6-6"/>',
    "chevron-right": '<path d="M9 18l6-6-6-6"/>',
    "search": '<circle cx="11" cy="11" r="8"/><path d="M21 21l-4.3-4.3"/>',
    "bell": (
        '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/>'
        '<path d="M13.73 21a2 2 0 0 1-3.46 0"/>'
    ),
    "home": (
        '<path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
        '<polyline points="9 22 9 12 15 12 15 22"/>'
    ),
    "user": (
        '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/>'
        '<circle cx="12" cy="7" r="4"/>'
    ),
    "users": (
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>'
        '<circle cx="9" cy="7" r="4"/>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/>'
        '<path d="M16 3.13a4 4 0 0 1 0 7.75"/>'
    ),
    "credit-card": (
        '<rect x="2" y="5" width="20" height="14" rx="2"/>'
        '<line x1="2" y1="10" x2="22" y2="10"/>'
    ),
    "calendar": (
        '<rect x="3" y="4" width="18" height="18" rx="2"/>'
        '<line x1="16" y1="2" x2="16" y2="6"/>'
        '<line x1="8" y1="2" x2="8" y2="6"/>'
        '<line x1="3" y1="10" x2="21" y2="10"/>'
    ),
    "clock": (
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="10"/>'
        '<line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/>'
    ),
    "eye": (
        '<path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "star": (
        '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 '
        '12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>'
    ),
    "layout-grid": (
        '<rect x="3" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1"/>'
    ),
    "bar-chart-2": (
        '<line x1="18" y1="20" x2="18" y2="10"/>'
        '<line x1="12" y1="20" x2="12" y2="4"/>'
        '<line x1="6" y1="20" x2="6" y2="14"/>'
    ),
    "trending-up": (
        '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
        '<polyline points="16 7 22 7 22 13"/>'
    ),
    "settings": (
        '<circle cx="12" cy="12" r="3"/>'
        '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06'
        'a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09'
        'A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83'
        'l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09'
        'A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83'
        'l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09'
        'a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83'
        'l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.604.852.997 1.51 1H21a2 2 0 1 1 0 4h-.09'
        'a1.65 1.65 0 0 0-1.51 1z"/>'
    ),
    "shopping-cart": (
        '<circle cx="8" cy="21" r="1"/><circle cx="19" cy="21" r="1"/>'
        '<path d="M2.05 2.05h2l2.66 12.42a2 2 0 0 0 2 1.58h9.78a2 2 0 0 0 1.95-1.57l1.65-7.43H5.12"/>'
    ),
    "receipt": (
        '<path d="M4 2v20l2-1 2 1 2-1 2 1 2-1 2 1 2-1 2 1V2l-2 1-2-1-2 1-2-1-2 1-2-1-2 1Z"/>'
        '<path d="M8 7h8"/><path d="M8 11h8"/><path d="M8 15h5"/>'
    ),
    "wifi": (
        '<path d="M5 12.55a11 11 0 0 1 14.08 0"/>'
        '<path d="M8.53 16.11a6 6 0 0 1 6.95 0"/>'
        '<line x1="12" y1="20" x2="12.01" y2="20"/>'
    ),
    "signal": (
        '<path d="M2 20h.01"/><path d="M7 20v-4"/>'
        '<path d="M12 20v-8"/><path d="M17 20V8"/><path d="M22 20V4"/>'
    ),
    "message-square": (
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
    ),
    "list-filter": (
        '<path d="M3 6h18"/><path d="M7 12h10"/><path d="M10 18h4"/>'
    ),
    "battery-full": (
        '<rect x="2" y="7" width="16" height="10" rx="2" ry="2"/>'
        '<line x1="22" y1="11" x2="22" y2="13"/>'
        '<rect x="4" y="9" width="12" height="6" rx="1" fill="currentColor" stroke="none"/>'
    ),
}

_TMPL_SIZE = 32


def _pt(x: float, y: float) -> tuple[int, int]:
    s = _TMPL_SIZE / 24.0
    return (int(round(x * s)), int(round(y * s)))


def _rasterize_template(name: str) -> tuple[np.ndarray, float]:
    """Rasterize a canonical 24x24 Lucide icon onto a 32x32 binary mask."""
    canvas = np.zeros((_TMPL_SIZE, _TMPL_SIZE), dtype=np.uint8)
    t = 2

    def line(x1: float, y1: float, x2: float, y2: float) -> None:
        cv2.line(canvas, _pt(x1, y1), _pt(x2, y2), 255, t, cv2.LINE_AA)

    def poly(pts: list[tuple[float, float]], closed: bool = False) -> None:
        arr = np.array([_pt(x, y) for x, y in pts], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [arr], closed, 255, t, cv2.LINE_AA)

    def rect(x: float, y: float, w: float, h: float) -> None:
        cv2.rectangle(canvas, _pt(x, y), _pt(x + w, y + h), 255, t)

    def circle(cx: float, cy: float, r: float) -> None:
        cv2.circle(canvas, _pt(cx, cy), max(1, int(round(r * _TMPL_SIZE / 24.0))), 255, t, cv2.LINE_AA)

    if name == "arrow-left":
        line(19, 12, 5, 12)
        poly([(12, 19), (5, 12), (12, 5)])
    elif name == "arrow-right":
        line(5, 12, 19, 12)
        poly([(12, 5), (19, 12), (12, 19)])
    elif name == "arrow-up-right":
        line(7, 17, 17, 7)
        poly([(7, 7), (17, 7), (17, 17)])
    elif name == "arrow-down-left":
        line(17, 7, 7, 17)
        poly([(17, 17), (7, 17), (7, 7)])
    elif name == "arrow-left-right":
        line(3, 6, 21, 6)
        poly([(17, 2), (21, 6), (17, 10)])
        line(21, 18, 3, 18)
        poly([(7, 22), (3, 18), (7, 14)])
    elif name == "plus":
        line(12, 5, 12, 19)
        line(5, 12, 19, 12)
    elif name == "x":
        line(18, 6, 6, 18)
        line(6, 6, 18, 18)
    elif name == "check":
        poly([(20, 6), (9, 17), (4, 12)])
    elif name == "chevron-down":
        poly([(6, 9), (12, 15), (18, 9)])
    elif name == "chevron-right":
        poly([(9, 18), (15, 12), (9, 6)])
    elif name == "search":
        circle(11, 11, 8)
        line(21, 21, 16.7, 16.7)
    elif name == "bell":
        poly([(6, 8), (6, 14), (3, 17), (21, 17), (18, 14), (18, 8)])
        cv2.ellipse(canvas, _pt(12, 8), (int(round(6 * _TMPL_SIZE / 24.0)), int(round(6 * _TMPL_SIZE / 24.0))), 0, 180, 360, 255, t, cv2.LINE_AA)
        line(10, 21, 14, 21)
    elif name == "home":
        poly([(3, 9), (12, 2), (21, 9), (21, 20), (3, 20)], closed=True)
        poly([(9, 20), (9, 12), (15, 12), (15, 20)])
    elif name == "user":
        circle(12, 7, 4)
        poly([(5, 21), (5, 18), (9, 15), (15, 15), (19, 18), (19, 21)])
    elif name == "users":
        circle(9, 7, 4)
        poly([(2, 21), (2, 18), (6, 15), (12, 15), (16, 18), (16, 21)])
        circle(17, 7, 3)
        poly([(19, 15), (22, 18), (22, 21)])
    elif name == "credit-card":
        rect(2, 5, 20, 14)
        line(2, 10, 22, 10)
    elif name == "calendar":
        rect(3, 4, 18, 18)
        line(16, 2, 16, 6)
        line(8, 2, 8, 6)
        line(3, 10, 21, 10)
    elif name == "clock":
        circle(12, 12, 10)
        poly([(12, 6), (12, 12), (16, 14)])
    elif name == "info":
        circle(12, 12, 10)
        line(12, 16, 12, 12)
        line(12, 8, 12, 8)
    elif name == "eye":
        cv2.ellipse(canvas, _pt(12, 12), (int(round(10 * _TMPL_SIZE / 24.0)), int(round(6 * _TMPL_SIZE / 24.0))), 0, 0, 360, 255, t, cv2.LINE_AA)
        circle(12, 12, 3)
    elif name == "star":
        poly(
            [
                (12, 2), (15.1, 8.3), (22, 9.3), (17, 14.1), (18.2, 21),
                (12, 17.8), (5.8, 21), (7, 14.1), (2, 9.3), (8.9, 8.3),
            ],
            closed=True,
        )
    elif name == "layout-grid":
        rect(3, 3, 7, 7)
        rect(14, 3, 7, 7)
        rect(14, 14, 7, 7)
        rect(3, 14, 7, 7)
    elif name == "bar-chart-2":
        line(18, 20, 18, 10)
        line(12, 20, 12, 4)
        line(6, 20, 6, 14)
    elif name == "trending-up":
        poly([(2, 17), (8.5, 10.5), (13.5, 15.5), (22, 7)])
        poly([(16, 7), (22, 7), (22, 13)])
    elif name == "settings":
        circle(12, 12, 3)
        circle(12, 12, 8)
        for ang in range(0, 360, 45):
            rad = np.deg2rad(ang)
            line(
                12 + 7.5 * np.cos(rad),
                12 + 7.5 * np.sin(rad),
                12 + 10.5 * np.cos(rad),
                12 + 10.5 * np.sin(rad),
            )
    elif name == "shopping-cart":
        poly([(2, 2), (5, 2), (7, 16), (19, 16), (21, 7), (6, 7)])
        circle(8, 20, 1.5)
        circle(18, 20, 1.5)
    elif name == "receipt":
        rect(4, 2, 16, 20)
        line(8, 7, 16, 7)
        line(8, 11, 16, 11)
        line(8, 15, 13, 15)
    elif name == "wifi":
        cv2.ellipse(canvas, _pt(12, 20), (int(round(10 * _TMPL_SIZE / 24.0)), int(round(10 * _TMPL_SIZE / 24.0))), 0, 225, 315, 255, t, cv2.LINE_AA)
        cv2.ellipse(canvas, _pt(12, 20), (int(round(6 * _TMPL_SIZE / 24.0)), int(round(6 * _TMPL_SIZE / 24.0))), 0, 225, 315, 255, t, cv2.LINE_AA)
        circle(12, 20, 1)
    elif name == "signal":
        line(4, 20, 4, 17)
        line(9, 20, 9, 14)
        line(14, 20, 14, 10)
        line(19, 20, 19, 5)
    elif name == "message-square":
        poly([(3, 5), (21, 5), (21, 17), (7, 17), (3, 21)], closed=True)
    elif name == "list-filter":
        line(3, 6, 21, 6)
        line(7, 12, 17, 12)
        line(10, 18, 14, 18)
    elif name == "battery-full":
        rect(2, 7, 16, 10)
        cv2.rectangle(canvas, _pt(4, 9), _pt(16, 15), 255, -1)
        line(21, 10, 21, 14)

    return _normalize_mask(canvas > 64)


def _normalize_mask(mask_bool: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Tight-crop a binary mask and center-fit onto a 32x32 grid preserving aspect.
    Returns `(normalized_mask_u8, tight_aspect_ratio)`.
    """
    ys, xs = np.nonzero(mask_bool)
    if ys.size < 4:
        return np.zeros((_TMPL_SIZE, _TMPL_SIZE), dtype=np.uint8), 1.0
    crop = (mask_bool[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]).astype(
        np.uint8
    ) * 255
    ch, cw = crop.shape
    aspect = float(cw) / max(float(ch), 1.0)
    target = _TMPL_SIZE - 4
    scale = min(target / float(cw), target / float(ch))
    nw = max(1, min(target, int(round(cw * scale))))
    nh = max(1, min(target, int(round(ch * scale))))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((_TMPL_SIZE, _TMPL_SIZE), dtype=np.uint8)
    oy = (_TMPL_SIZE - nh) // 2
    ox = (_TMPL_SIZE - nw) // 2
    out[oy : oy + nh, ox : ox + nw] = (resized >= 96).astype(np.uint8) * 255
    return out, aspect


@dataclass(frozen=True)
class _IconTemplate:
    name: str
    mask: np.ndarray
    dist_map: np.ndarray
    fill_ratio: float
    aspect_ratio: float


@dataclass(frozen=True)
class IconMatchResult:
    icon_name: str
    svg_markup: str
    foreground_hex: str
    score: float


_COMPILED_TEMPLATES: Optional[list[_IconTemplate]] = None


def _get_templates() -> list[_IconTemplate]:
    global _COMPILED_TEMPLATES
    if _COMPILED_TEMPLATES is not None:
        return _COMPILED_TEMPLATES
    templates: list[_IconTemplate] = []
    for name in _ICON_SVG_BODIES:
        mask, aspect = _rasterize_template(name)
        if int(np.count_nonzero(mask)) < 4:
            continue
        inv = (mask == 0).astype(np.uint8)
        dist_map = cv2.distanceTransform(inv, cv2.DIST_L2, 3)
        templates.append(
            _IconTemplate(
                name=name,
                mask=mask,
                dist_map=dist_map,
                fill_ratio=float(np.mean(mask[2:-2, 2:-2] > 0)),
                aspect_ratio=aspect,
            )
        )
    _COMPILED_TEMPLATES = templates
    return templates


def render_lucide_svg(icon_name: str, color_hex: str, width: int, height: int) -> str:
    body = _ICON_SVG_BODIES[icon_name].replace("currentColor", color_hex)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color_hex}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    )


def _fg_secondary_color_std(pixels: np.ndarray) -> float:
    if pixels.shape[0] < 9:
        return 0.0
    centered = pixels - np.mean(pixels, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(float(pixels.shape[0]), 1.0)
    eigvals = np.linalg.eigvalsh(cov)
    return float(np.sqrt(max(0.0, float(eigvals[1]))))


SIGLIP_MIN_COSINE_SIMILARITY = 0.82


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr
    return arr / norm


def _preprocess_siglip_patch(patch: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize RGB patch to (1, 3, size, size) normalized to [-1, 1] for SigLIP ONNX."""
    rgb = patch[:, :, :3].astype(np.uint8)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_BICUBIC)
    arr = (resized.astype(np.float32) / 127.5) - 1.0
    chw = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def build_icon_index(
    output_path: Path,
    embed_fn: Callable[[np.ndarray], np.ndarray],
    icon_names: Optional[list[str]] = None,
) -> Path:
    """
    Precompute L2-normalized SigLIP embeddings for the local Lucide/Tabler icon
    library and persist them to `output_path` (`icon_index.npz`).
    """
    names = list(icon_names) if icon_names is not None else sorted(_ICON_SVG_BODIES.keys())
    vectors: list[np.ndarray] = []
    valid_names: list[str] = []
    for name in names:
        if name not in _ICON_SVG_BODIES:
            continue
        mask, _ = _rasterize_template(name)
        # Render dark strokes on white canvas (3-channel RGB) for SigLIP embedding
        canvas = np.full((_TMPL_SIZE, _TMPL_SIZE, 3), 255, dtype=np.uint8)
        canvas[mask > 0] = (15, 23, 42)
        emb = _l2_normalize(embed_fn(canvas))
        vectors.append(emb.reshape(-1))
        valid_names.append(name)

    if not vectors:
        raise ValueError("No valid icons provided to build_icon_index.")

    mat = np.stack(vectors, axis=0).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_path),
        names=np.array(valid_names, dtype=object),
        embeddings=mat,
    )
    return output_path


class SigLIPIconMatcher:
    """
    Semantic icon matcher using `SigLIP-Base` ONNX embeddings + precomputed
    normalized Lucide/Tabler icon index (`icon_index.npz`).

    Matches via cosine similarity:
      - `score >= 0.82`: emits the matched clean Lucide/Tabler SVG vector.
      - `score < 0.82`: returns `None` (never falls back to `search`/`menu`/`circle`;
        caller emits a clean Bezier-traced SVG via `vectorizer.py`).
    """

    def __init__(
        self,
        *,
        index_path: Optional[Path] = None,
        onnx_model_path: Optional[Path] = None,
        min_score: float = SIGLIP_MIN_COSINE_SIMILARITY,
        embed_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        names: Optional[list[str]] = None,
        embeddings: Optional[np.ndarray] = None,
    ) -> None:
        env_idx = os.environ.get("SNAPFIGMA_ICON_INDEX_PATH", "").strip()
        env_onnx = os.environ.get("SNAPFIGMA_SIGLIP_ONNX_PATH", "").strip()
        self.index_path = index_path or (Path(env_idx) if env_idx else None)
        self.onnx_model_path = onnx_model_path or (Path(env_onnx) if env_onnx else None)
        self.min_score = min_score
        self._embed_fn = embed_fn
        self._session: Optional[Any] = None
        self._names: Optional[list[str]] = list(names) if names is not None else None
        self._embeddings: Optional[np.ndarray] = None
        if embeddings is not None:
            mat = np.asarray(embeddings, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            self._embeddings = mat / np.maximum(norms, 1e-8)

    def _load_index(self) -> tuple[list[str], np.ndarray] | None:
        if self._names is not None and self._embeddings is not None:
            return self._names, self._embeddings
        if self.index_path is None or not self.index_path.exists():
            return None
        data = np.load(str(self.index_path), allow_pickle=True)
        names = [str(n) for n in data["names"].tolist()]
        mat = np.asarray(data["embeddings"], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        self._names = names
        self._embeddings = mat / np.maximum(norms, 1e-8)
        return self._names, self._embeddings

    def _embed(self, patch: np.ndarray) -> Optional[np.ndarray]:
        if self._embed_fn is not None:
            return _l2_normalize(self._embed_fn(patch).reshape(-1))
        if self.onnx_model_path is None or not self.onnx_model_path.exists():
            return None
        if self._session is None:
            import onnxruntime as ort  # type: ignore[import-not-found]

            providers = resolve_device().onnx_providers_list()
            self._session = ort.InferenceSession(
                str(self.onnx_model_path), providers=providers
            )
        inp = _preprocess_siglip_patch(patch)
        input_name = self._session.get_inputs()[0].name
        out = self._session.run(None, {input_name: inp})[0]
        return _l2_normalize(np.asarray(out, dtype=np.float32).reshape(-1))

    @property
    def is_ready(self) -> bool:
        has_index = (self._names is not None and self._embeddings is not None) or (
            self.index_path is not None and self.index_path.exists()
        )
        has_encoder = self._embed_fn is not None or (
            self.onnx_model_path is not None and self.onnx_model_path.exists()
        )
        return has_index and has_encoder

    def match(
        self,
        patch: np.ndarray,
        bg_rgb: tuple[int, int, int],
        min_score: Optional[float] = None,
    ) -> Optional[IconMatchResult]:
        if patch.ndim != 3 or patch.shape[2] < 3:
            return None
        h, w = patch.shape[:2]
        if h < 8 or w < 8:
            return None

        loaded = self._load_index()
        if loaded is None:
            return None
        names, mat = loaded
        query = self._embed(patch)
        if query is None or mat.shape[1] != query.shape[0]:
            return None

        sims = mat @ query
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        threshold = self.min_score if min_score is None else min_score
        if best_score < threshold:
            return None

        best_name = names[best_idx]
        if best_name not in _ICON_SVG_BODIES:
            return None

        # Sample foreground ink color from pixels contrasting against `bg_rgb`
        rgb = patch[:, :, :3].astype(np.float32)
        bg = np.array(bg_rgb, dtype=np.float32)
        dist = np.linalg.norm(rgb - bg, axis=2)
        fg_pixels = rgb[dist >= 24.0]
        if fg_pixels.size == 0:
            fg_hex = "#0F172A" if float(np.mean(bg)) > 128.0 else "#FFFFFF"
        else:
            med_rgb = np.median(fg_pixels, axis=0)
            fg_hex = rgb_to_hex(int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]))

        return IconMatchResult(
            icon_name=best_name,
            svg_markup=render_lucide_svg(best_name, fg_hex, w, h),
            foreground_hex=fg_hex,
            score=round(best_score, 4),
        )


_DEFAULT_SIGLIP_MATCHER: Optional[SigLIPIconMatcher] = None


def get_default_siglip_matcher() -> SigLIPIconMatcher:
    global _DEFAULT_SIGLIP_MATCHER
    if _DEFAULT_SIGLIP_MATCHER is None:
        _DEFAULT_SIGLIP_MATCHER = SigLIPIconMatcher()
    return _DEFAULT_SIGLIP_MATCHER


def match_lucide_icon(
    patch: np.ndarray,
    bg_rgb: tuple[int, int, int],
    min_score: float = SIGLIP_MIN_COSINE_SIMILARITY,
    siglip_matcher: Optional[SigLIPIconMatcher] = None,
) -> Optional[IconMatchResult]:
    """
    Match a cropped monochrome UI icon RGB patch against the local 24x24
    Lucide/Tabler SVG library.

    1. When `SigLIPIconMatcher` is configured (`SNAPFIGMA_ICON_INDEX_PATH` +
       `SNAPFIGMA_SIGLIP_ONNX_PATH` or injected `siglip_matcher`), matches via
       L2-normalized SigLIP cosine similarity (`score >= 0.82`).
    2. Otherwise falls back to the strict pixel-IoU + bidirectional 1px hit-rate
       + symmetric Chamfer matcher.
    3. Below threshold, ALWAYS returns `None` (never falls back to
       `search`/`menu`/`circle`) so `vectorizer.py` emits a clean Bezier SVG.
    """
    if patch.ndim != 3 or patch.shape[2] < 3:
        return None
    h, w = patch.shape[:2]
    if h < 8 or w < 8:
        return None

    matcher = siglip_matcher if siglip_matcher is not None else get_default_siglip_matcher()
    if matcher.is_ready:
        return matcher.match(patch, bg_rgb, min_score=min_score)

    rgb = patch[:, :, :3].astype(np.float32)
    bg = np.array(bg_rgb, dtype=np.float32)
    dist = np.linalg.norm(rgb - bg, axis=2)

    mask_raw = dist >= 28.0
    if int(np.count_nonzero(mask_raw)) < 6:
        lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        bg_lum = 0.2126 * bg[0] + 0.7152 * bg[1] + 0.0722 * bg[2]
        delta = np.clip(np.abs(lum - bg_lum), 0.0, 255.0).astype(np.uint8)
        if int(delta.max()) < 14:
            return None
        _, otsu = cv2.threshold(delta, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask_raw = otsu > 0
        if int(np.count_nonzero(mask_raw)) < 6:
            return None

    # Solid filled icons (> 58% fill) like solid blue badges or Apple logo
    # should NOT be replaced by thin-stroke Lucide templates.
    raw_fill = float(np.mean(mask_raw))
    if raw_fill > 0.58:
        return None

    fg_pixels = rgb[mask_raw]
    # Reject multi-color logos/icons so they preserve their true colors via
    # multi-layer vector tracing instead of monochrome Lucide replacement.
    if _fg_secondary_color_std(fg_pixels) >= 14.0:
        return None

    med_rgb = np.median(fg_pixels, axis=0)
    fg_hex = rgb_to_hex(int(med_rgb[0]), int(med_rgb[1]), int(med_rgb[2]))

    norm_mask, q_aspect = _normalize_mask(mask_raw)
    if int(np.count_nonzero(norm_mask)) < 8:
        return None

    # Tight-cropped fill ratio cleanly separates solid filled badges/logos
    # (circle = 0.78, square = 1.0) from stroke-based Lucide icons (~0.12-0.44).
    tight_fill = float(np.mean(norm_mask[2:-2, 2:-2] > 0))
    if tight_fill > 0.50:
        return None

    inv_q = (norm_mask == 0).astype(np.uint8)
    q_dist = cv2.distanceTransform(inv_q, cv2.DIST_L2, 3)
    q_bool = norm_mask > 0
    kernel3 = np.ones((3, 3), dtype=np.uint8)
    q_dil = cv2.dilate(norm_mask, kernel3, iterations=1) > 0

    best_name: Optional[str] = None
    best_score = 0.0

    for tmpl in _get_templates():
        if abs(tight_fill - tmpl.fill_ratio) > 0.16:
            continue
        if abs(q_aspect - tmpl.aspect_ratio) > 0.28:
            continue

        t_bool = tmpl.mask > 0
        # Hard non-dilated pixel-IoU gate prevents busy templates like
        # 'settings', 'calendar', 'layout-grid', 'eye', or 'briefcase' from
        # hijacking unrelated icons or brand logos.
        inter = int(np.count_nonzero(q_bool & t_bool))
        union = int(np.count_nonzero(q_bool | t_bool))
        raw_iou = float(inter) / max(float(union), 1.0)
        if raw_iou < 0.45:
            continue

        # Symmetric Chamfer distance (lower = better, 0 = identical)
        d_q2t = float(np.mean(tmpl.dist_map[q_bool]))
        d_t2q = float(np.mean(q_dist[t_bool]))
        chamfer = 0.5 * (d_q2t + d_t2q)
        if chamfer > 1.25:
            continue
        chamfer_sim = float(np.exp(-chamfer / 2.2))

        # Bidirectional 1px-tolerance hit-rate: BOTH query and template must
        # closely cover each other (eliminates subset/superset false matches).
        t_dil = cv2.dilate(tmpl.mask, kernel3, iterations=1) > 0
        hit_q = float(np.mean(t_dil[q_bool]))
        hit_t = float(np.mean(q_dil[t_bool]))
        if hit_q < 0.85 or hit_t < 0.85:
            continue
        f1 = (2.0 * hit_q * hit_t) / max(hit_q + hit_t, 1e-6)

        score = 0.30 * raw_iou + 0.35 * chamfer_sim + 0.35 * f1
        if score > best_score:
            best_score = score
            best_name = tmpl.name

    if best_name is None or best_score < min_score:
        return None

    svg = render_lucide_svg(best_name, fg_hex, w, h)
    return IconMatchResult(
        icon_name=best_name,
        svg_markup=svg,
        foreground_hex=fg_hex,
        score=round(best_score, 4),
    )
