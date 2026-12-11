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


def _sample_patch_border_hex(image: Image.Image, bounds: dict[str, float]) -> str:
    img_w, img_h = image.size
    x1 = max(0, min(img_w - 1, int(round(float(bounds.get("x", 0))))))
    y1 = max(0, min(img_h - 1, int(round(float(bounds.get("y", 0))))))
    w = max(1, int(round(float(bounds.get("width", 1)))))
    h = max(1, int(round(float(bounds.get("height", 1)))))
    x2 = max(x1 + 1, min(img_w, x1 + w))
    y2 = max(y1 + 1, min(img_h, y1 + h))

    patch = np.asarray(image.crop((x1, y1, x2, y2)), dtype=np.float32)
    ph, pw, _ = patch.shape
    b = max(1, min(2, ph // 2, pw // 2))
    border = np.concatenate(
        [
            patch[:b, :, :].reshape(-1, 3),
            patch[ph - b :, :, :].reshape(-1, 3),
            patch[:, :b, :].reshape(-1, 3),
            patch[:, pw - b :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return _rgb_to_hex(np.median(border, axis=0))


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
    sampled_hex = _sample_patch_border_hex(original_img, bounds or {})

    if ntype == "FRAME":
        node["fills"] = [{"type": "SOLID", "color": sampled_hex}]
        if node.get("itemSpacing") is not None and float(node["itemSpacing"]) < 0:
            node["itemSpacing"] = 0.0
        pad = node.get("padding")
        if isinstance(pad, dict):
            for side in ("top", "right", "bottom", "left"):
                if pad.get(side) is not None and float(pad[side]) < 0:
                    pad[side] = 0.0
    elif ntype == "VECTOR":
        node["color"] = sampled_hex
    elif ntype == "TEXT":
        # Update color shorthand if no explicit fills override
        if not node.get("fills"):
            node["color"] = sampled_hex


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

    def verify_and_repair(
        self,
        original_bytes: bytes,
        ir_doc: dict[str, Any],
        max_passes: int = 1,
    ) -> VerificationResult:
        if not original_bytes:
            raise ValueError("original_bytes must not be empty.")

        original_img = Image.open(BytesIO(original_bytes)).convert("RGB")
        rendered_img = self.renderer.render(ir_doc)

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
        if allowed_passes == 0 or not mismatches:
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

        # Single bounded repair pass on mismatched subtrees only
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

        repaired_img = self.renderer.render(candidate_doc)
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
