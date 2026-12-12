from __future__ import annotations

import copy
from io import BytesIO
from typing import Any, Optional

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from visual_verifier.metrics import (
    RegionMismatch,
    compute_lpips,
    compute_ssim,
    find_mismatched_regions,
)
from visual_verifier.renderer import PillowPreviewRenderer, PreviewRenderer
from visual_verifier.residual_recovery import recover_missing_residuals


class VerificationResult(BaseModel):
    ir_doc: dict[str, Any]
    initial_ssim: float = Field(ge=0.0, le=1.0)
    initial_lpips: float = Field(ge=0.0, le=1.0)
    final_ssim: float = Field(ge=0.0, le=1.0)
    final_lpips: float = Field(ge=0.0, le=1.0)
    passes_executed: int = Field(ge=0)
    repaired_node_ids: list[str] = Field(default_factory=list)
    mismatched_regions: list[RegionMismatch] = Field(default_factory=list)
    improved: bool = False


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r = max(0, min(255, int(round(float(rgb[0])))))
    g = max(0, min(255, int(round(float(rgb[1])))))
    b = max(0, min(255, int(round(float(rgb[2])))))
    return f"#{r:02X}{g:02X}{b:02X}"


def _sample_patch_interior_hex(image: Image.Image, bounds: dict[str, float]) -> str:
    """
    Sample a frame's interior surface fill color without letting a 1-2px outer
    border stroke or drop shadow pollute the fill.
    """
    img_w, img_h = image.size
    x1 = max(0, min(img_w - 1, int(round(float(bounds.get("x", 0))))))
    y1 = max(0, min(img_h - 1, int(round(float(bounds.get("y", 0))))))
    w = max(1, int(round(float(bounds.get("width", 1)))))
    h = max(1, int(round(float(bounds.get("height", 1)))))
    x2 = max(x1 + 1, min(img_w, x1 + w))
    y2 = max(y1 + 1, min(img_h, y1 + h))

    patch = np.asarray(image.crop((x1, y1, x2, y2)), dtype=np.float32)
    ph, pw, _ = patch.shape
    if ph >= 14 and pw >= 14:
        inset = 4
        inner = patch[inset:-inset, inset:-inset, :]
        ih, iw, _ = inner.shape
        b = max(1, min(2, ih // 2, iw // 2))
        ring = np.concatenate(
            [
                inner[:b, :, :].reshape(-1, 3),
                inner[ih - b :, :, :].reshape(-1, 3),
                inner[:, :b, :].reshape(-1, 3),
                inner[:, iw - b :, :].reshape(-1, 3),
            ],
            axis=0,
        )
        return _rgb_to_hex(np.median(ring, axis=0))

    # For thin bars / dividers / small chips, sample the interior core rather than corners
    if ph >= 4 and pw >= 4:
        core = patch[1:-1, 1:-1, :].reshape(-1, 3)
        return _rgb_to_hex(np.median(core, axis=0))

    return _rgb_to_hex(np.median(patch.reshape(-1, 3), axis=0))


def _repair_node_in_place(
    node: dict[str, Any],
    original_img: Image.Image,
    canvas_w: float,
    canvas_h: float,
) -> None:
    bounds = node.get("bounds")
    if isinstance(bounds, dict):
        x = max(0.0, min(canvas_w, float(bounds.get("x", 0.0))))
        y = max(0.0, min(canvas_h, float(bounds.get("y", 0.0))))
        w = max(0.0, min(canvas_w - x, float(bounds.get("width", 0.0))))
        h = max(0.0, min(canvas_h - y, float(bounds.get("height", 0.0))))
        bounds["x"] = x
        bounds["y"] = y
        bounds["width"] = w
        bounds["height"] = h

    ntype = node.get("type")
    if ntype == "FRAME":
        # Only re-sample fill for non-circular frames that already have an
        # explicit fill; circular frames use annular sampling in color_sampler.
        cr = node.get("cornerRadius")
        b_w = float((bounds or {}).get("width", 0.0))
        b_h = float((bounds or {}).get("height", 0.0))
        is_circular = (
            isinstance(cr, (int, float))
            and min(b_w, b_h) > 0
            and float(cr) >= min(b_w, b_h) * 0.45
            and 0.8 <= (b_w / max(b_h, 1.0)) <= 1.25
        )
        has_gradient = any(
            isinstance(f, dict) and f.get("type") in ("GRADIENT_LINEAR", "GRADIENT_RADIAL")
            for f in (node.get("fills") or [])
        )
        if node.get("fills") and not is_circular and not has_gradient:
            sampled_hex = _sample_patch_interior_hex(original_img, bounds or {})
            node["fills"] = [{"type": "SOLID", "color": sampled_hex}]
        if node.get("itemSpacing") is not None and float(node["itemSpacing"]) < 0:
            node["itemSpacing"] = 0.0
        pad = node.get("padding")
        if isinstance(pad, dict):
            for side in ("top", "right", "bottom", "left"):
                if pad.get(side) is not None and float(pad[side]) < 0:
                    pad[side] = 0.0
    # Never overwrite TEXT or VECTOR foreground ink colors with perimeter
    # background pixels: PillowPreviewRenderer cannot match real font/SVG
    # rasterization, so border-sampling TEXT/VECTOR turns them invisible.


def _index_nodes(root: dict[str, Any]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}

    def walk(node: dict[str, Any]) -> None:
        nid = node.get("id")
        if isinstance(nid, str) and nid:
            index[nid] = node
        for child in node.get("children") or []:
            if isinstance(child, dict):
                walk(child)

    walk(root)
    return index


class VisualVerifier:
    """
    Renders an IR v1 DesignDocument, computes global SSIM & LPIPS against the
    original screenshot, identifies mismatched node patches, and runs a strictly
    bounded (max 1 pass) subtree repair that never regresses visual quality.
    """

    HARD_MAX_PASSES = 1

    def __init__(
        self,
        renderer: Optional[PreviewRenderer] = None,
        mismatch_threshold: float = 0.10,
    ) -> None:
        self.renderer = renderer or PillowPreviewRenderer()
        self.mismatch_threshold = mismatch_threshold

    def _render_preview(
        self,
        ir_doc: dict[str, Any],
        original_img: Image.Image,
    ) -> Image.Image:
        try:
            return self.renderer.render(ir_doc, original_image=original_img)
        except TypeError:
            return self.renderer.render(ir_doc)

    def verify_and_repair(
        self,
        original_bytes: bytes,
        ir_doc: dict[str, Any],
        max_passes: int = 1,
    ) -> VerificationResult:
        if not original_bytes:
            raise ValueError("original_bytes must not be empty.")

        original_img = Image.open(BytesIO(original_bytes)).convert("RGB")
        rendered_img = self._render_preview(ir_doc, original_img)

        initial_ssim = compute_ssim(original_img, rendered_img)
        initial_lpips = compute_lpips(original_img, rendered_img)
        initial_error = (1.0 - initial_ssim) + initial_lpips

        mismatches = find_mismatched_regions(
            original_img,
            rendered_img,
            ir_doc,
            threshold=self.mismatch_threshold,
        )

        allowed_passes = min(max(0, int(max_passes)), self.HARD_MAX_PASSES)
        if allowed_passes == 0:
            return VerificationResult(
                ir_doc=ir_doc,
                initial_ssim=round(initial_ssim, 4),
                initial_lpips=round(initial_lpips, 4),
                final_ssim=round(initial_ssim, 4),
                final_lpips=round(initial_lpips, 4),
                passes_executed=0,
                repaired_node_ids=[],
                mismatched_regions=mismatches,
                improved=False,
            )

        # Single bounded repair + closed-loop residual recovery pass
        candidate_doc = copy.deepcopy(ir_doc)
        canvas = candidate_doc.get("canvas") or {}
        canvas_w = float(canvas.get("width", original_img.width))
        canvas_h = float(canvas.get("height", original_img.height))

        root = candidate_doc.get("root")
        repaired_ids: list[str] = []
        if isinstance(root, dict):
            node_index = _index_nodes(root)
            for region in mismatches:
                target = node_index.get(region.node_id)
                if target is not None:
                    _repair_node_in_place(target, original_img, canvas_w, canvas_h)
                    repaired_ids.append(region.node_id)

        # Re-render after node fill repairs so residual recovery only flags
        # genuinely missing elements rather than stale repaired-card diffs.
        residual_base_img = (
            self._render_preview(candidate_doc, original_img)
            if repaired_ids
            else rendered_img
        )
        recovered_ids = recover_missing_residuals(
            original_img, residual_base_img, candidate_doc
        )
        repaired_ids.extend(recovered_ids)

        if not repaired_ids:
            return VerificationResult(
                ir_doc=ir_doc,
                initial_ssim=round(initial_ssim, 4),
                initial_lpips=round(initial_lpips, 4),
                final_ssim=round(initial_ssim, 4),
                final_lpips=round(initial_lpips, 4),
                passes_executed=0,
                repaired_node_ids=[],
                mismatched_regions=mismatches,
                improved=False,
            )

        repaired_img = self._render_preview(candidate_doc, original_img)
        repaired_ssim = compute_ssim(original_img, repaired_img)
        repaired_lpips = compute_lpips(original_img, repaired_img)
        repaired_error = (1.0 - repaired_ssim) + repaired_lpips

        if repaired_error < initial_error:
            return VerificationResult(
                ir_doc=candidate_doc,
                initial_ssim=round(initial_ssim, 4),
                initial_lpips=round(initial_lpips, 4),
                final_ssim=round(repaired_ssim, 4),
                final_lpips=round(repaired_lpips, 4),
                passes_executed=1,
                repaired_node_ids=repaired_ids,
                mismatched_regions=mismatches,
                improved=True,
            )

        # Never regress: discard candidate if perceptual error did not strictly improve
        return VerificationResult(
            ir_doc=ir_doc,
            initial_ssim=round(initial_ssim, 4),
            initial_lpips=round(initial_lpips, 4),
            final_ssim=round(initial_ssim, 4),
            final_lpips=round(initial_lpips, 4),
            passes_executed=1,
            repaired_node_ids=[],
            mismatched_regions=mismatches,
            improved=False,
        )
