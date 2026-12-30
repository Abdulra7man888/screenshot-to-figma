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
from visual_verifier.residual_recovery import (
    PatchProposer,
    convergent_refine,
    propose_deterministic_tile_patches,
    propose_hybrid_tile_patches,
)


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


def _sample_mode_rgb(pixels: np.ndarray) -> np.ndarray:
    """3D quantized RGB histogram mode refined by ±10 RGB median."""
    if pixels.shape[0] == 0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float32)
    if pixels.shape[0] < 16:
        return np.median(pixels, axis=0)
    q = np.clip((pixels // 4).astype(np.int32), 0, 63)
    packed = q[:, 0] * 4096 + q[:, 1] * 64 + q[:, 2]
    vals, counts = np.unique(packed, return_counts=True)
    top_val = int(vals[int(np.argmax(counts))])
    peak = np.array(
        [
            (top_val // 4096) * 4 + 2,
            ((top_val // 64) % 64) * 4 + 2,
            (top_val % 64) * 4 + 2,
        ],
        dtype=np.float32,
    )
    near = pixels[np.linalg.norm(pixels - peak, axis=1) <= 10.0]
    if near.shape[0] >= 4:
        return np.median(near, axis=0)
    return np.median(pixels, axis=0)


def _sample_patch_interior_hex(
    image: Image.Image,
    bounds: dict[str, float],
    child_boxes: Optional[list[tuple[float, float, float, float]]] = None,
) -> str:
    """
    Sample a frame's true interior surface fill color via child-masked 3D RGB
    histogram mode so borders, drop shadows, text, and child cards never
    pollute or overwrite the real background surface hex.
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
        surface = inner.reshape(-1, 3)
        if child_boxes and ih >= 8 and iw >= 8:
            uncovered = np.ones((ih, iw), dtype=bool)
            ox, oy = x1 + inset, y1 + inset
            for cx1, cy1, cx2, cy2 in child_boxes:
                lx1 = max(0, min(iw, int(round(cx1)) - ox - 2))
                ly1 = max(0, min(ih, int(round(cy1)) - oy - 2))
                lx2 = max(0, min(iw, int(round(cx2)) - ox + 2))
                ly2 = max(0, min(ih, int(round(cy2)) - oy + 2))
                if lx2 > lx1 and ly2 > ly1:
                    uncovered[ly1:ly2, lx1:lx2] = False
            free_px = inner[uncovered]
            if free_px.shape[0] >= 24:
                surface = free_px
        return _rgb_to_hex(_sample_mode_rgb(surface))

    # For thin bars / dividers / small chips, sample the interior core rather than corners
    if ph >= 4 and pw >= 4:
        core = patch[1:-1, 1:-1, :].reshape(-1, 3)
        return _rgb_to_hex(_sample_mode_rgb(core))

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
            c_boxes: list[tuple[float, float, float, float]] = []
            for ch in node.get("children") or []:
                if isinstance(ch, dict) and isinstance(ch.get("bounds"), dict):
                    cb = ch["bounds"]
                    cx = float(cb.get("x", 0.0))
                    cy = float(cb.get("y", 0.0))
                    c_boxes.append(
                        (cx, cy, cx + float(cb.get("width", 0.0)), cy + float(cb.get("height", 0.0)))
                    )
            sampled_hex = _sample_patch_interior_hex(
                original_img, bounds or {}, child_boxes=c_boxes
            )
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
    original screenshot, repairs mismatched frame fills, and runs the SSIM-gated
    convergent render-and-refine loop (`convergent_refine`, up to 3 iterations)
    with strict monotonic rollback (never regresses visual quality).
    """

    HARD_MAX_PASSES = 3

    def __init__(
        self,
        renderer: Optional[PreviewRenderer] = None,
        mismatch_threshold: float = 0.10,
        target_ssim: float = 0.97,
        patch_proposer: Optional[PatchProposer] = None,
    ) -> None:
        self.renderer = renderer or PillowPreviewRenderer()
        self.mismatch_threshold = mismatch_threshold
        self.target_ssim = target_ssim
        self.patch_proposer = patch_proposer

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
        mode: str = "deterministic",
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

        # 1. Deterministic frame fill repair on mismatched nodes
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

        # Gate deterministic fill repair monotonically before VLM refine
        working_doc = ir_doc
        working_ssim = initial_ssim
        working_lpips = initial_lpips
        working_error = initial_error
        accepted_ids: list[str] = []
        passes_used = 0

        if repaired_ids:
            fill_img = self._render_preview(candidate_doc, original_img)
            fill_ssim = compute_ssim(original_img, fill_img)
            fill_lpips = compute_lpips(original_img, fill_img)
            fill_error = (1.0 - fill_ssim) + fill_lpips
            passes_used = 1
            if fill_error < initial_error:
                working_doc = candidate_doc
                working_ssim = fill_ssim
                working_lpips = fill_lpips
                working_error = fill_error
                accepted_ids.extend(repaired_ids)

        # 2. SSIM-gated convergent render-and-refine loop (stops early at target_ssim)
        remaining_iters = allowed_passes - passes_used
        if working_ssim < self.target_ssim and remaining_iters > 0:
            active_proposer: PatchProposer
            if self.patch_proposer is not None:
                active_proposer = self.patch_proposer
            elif str(mode).strip().lower() == "hybrid":
                active_proposer = propose_hybrid_tile_patches
            else:
                active_proposer = propose_deterministic_tile_patches
            refine_res = convergent_refine(
                original_img,
                working_doc,
                max_iters=remaining_iters,
                target_ssim=self.target_ssim,
                renderer=self.renderer,
                patch_proposer=active_proposer,
            )
            passes_used += refine_res.iterations
            if refine_res.applied_patches > 0 and refine_res.final_ssim > working_ssim:
                refined_img = self._render_preview(refine_res.ir_doc, original_img)
                refined_lpips = compute_lpips(original_img, refined_img)
                working_doc = refine_res.ir_doc
                working_ssim = refine_res.final_ssim
                working_lpips = refined_lpips
                working_error = (1.0 - working_ssim) + working_lpips
                for nid in refine_res.applied_node_ids:
                    if nid not in accepted_ids:
                        accepted_ids.append(nid)

        improved = working_error < initial_error and bool(accepted_ids)
        return VerificationResult(
            ir_doc=working_doc if improved else ir_doc,
            initial_ssim=round(initial_ssim, 4),
            initial_lpips=round(initial_lpips, 4),
            final_ssim=round(working_ssim if improved else initial_ssim, 4),
            final_lpips=round(working_lpips if improved else initial_lpips, 4),
            passes_executed=passes_used,
            repaired_node_ids=accepted_ids if improved else [],
            mismatched_regions=mismatches,
            improved=improved,
        )
