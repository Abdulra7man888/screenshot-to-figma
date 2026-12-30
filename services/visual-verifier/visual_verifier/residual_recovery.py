from __future__ import annotations

import base64
import copy
import json
import os
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Literal, Optional
from urllib.parse import urlparse

import httpx
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from visual_verifier.metrics import compute_ssim
from visual_verifier.renderer import PillowPreviewRenderer, PreviewRenderer

PatchOp = Literal[
    "update_style",
    "update_bounds",
    "add_node",
    "remove_node",
    "reparent_node",
]

DEFAULT_VLM_URL = "http://127.0.0.1:11434/v1"
DEFAULT_VLM_MODEL = "qwen2.5vl:7b"


@dataclass(frozen=True)
class TileError:
    x1: int
    y1: int
    x2: int
    y2: int
    ssim: float
    l1_delta: float
    error_score: float


class IRPatch(BaseModel):
    op: PatchOp
    node_id: Optional[str] = None
    parent_id: Optional[str] = None
    updates: dict[str, Any] = Field(default_factory=dict)
    node: Optional[dict[str, Any]] = None


@dataclass
class RefineResult:
    ir_doc: dict[str, Any]
    initial_ssim: float
    final_ssim: float
    iterations: int
    applied_node_ids: list[str] = field(default_factory=list)
    applied_patches: int = 0
    rolled_back_patches: int = 0


PatchProposer = Callable[
    [Image.Image, Image.Image, tuple[int, int, int, int], list[dict[str, Any]]],
    list[IRPatch],
]


def _resolve_vlm_endpoint() -> tuple[str, str, float, bool]:
    try:
        from vision_pipeline.runtime import resolve_device

        cfg = resolve_device()
        return cfg.vlm_url, cfg.vlm_model, cfg.vlm_timeout_sec, cfg.vlm_enabled
    except Exception:
        url = os.environ.get("SNAPFIGMA_VLM_URL", DEFAULT_VLM_URL).strip().rstrip("/") or DEFAULT_VLM_URL
        model = os.environ.get("SNAPFIGMA_VLM_MODEL", DEFAULT_VLM_MODEL).strip() or DEFAULT_VLM_MODEL
        enabled = os.environ.get("SNAPFIGMA_ENABLE_VLM", "true").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        return url, model, 120.0, enabled


def compute_tile_error_map(
    original_img: Image.Image,
    rendered_img: Image.Image,
    tile_size: int = 64,
) -> list[TileError]:
    """
    Partition the canvas into `tile_size x tile_size` tiles and compute a
    perceptual error score `(1 - SSIM) + normalized_L1_RGB_delta` per tile,
    sorted descending by error.
    """
    orig_rgb = original_img.convert("RGB")
    rend_rgb = rendered_img.convert("RGB")
    if rend_rgb.size != orig_rgb.size:
        rend_rgb = rend_rgb.resize(orig_rgb.size, Image.Resampling.BILINEAR)

    w, h = orig_rgb.size
    step = max(16, int(tile_size))
    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
    rend_arr = np.asarray(rend_rgb, dtype=np.float32)

    tiles: list[TileError] = []
    ys_grid = [y for y in range(0, h, step) if (h - y) >= max(16, step // 3) or y == 0]
    xs_grid = [x for x in range(0, w, step) if (w - x) >= max(16, step // 3) or x == 0]
    for yi, y1 in enumerate(ys_grid):
        y2 = ys_grid[yi + 1] if yi + 1 < len(ys_grid) else h
        for xi, x1 in enumerate(xs_grid):
            x2 = xs_grid[xi + 1] if xi + 1 < len(xs_grid) else w
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            o_crop = orig_rgb.crop((x1, y1, x2, y2))
            r_crop = rend_rgb.crop((x1, y1, x2, y2))
            tile_ssim = compute_ssim(o_crop, r_crop)
            l1 = float(np.mean(np.abs(orig_arr[y1:y2, x1:x2] - rend_arr[y1:y2, x1:x2]))) / 255.0
            err = (1.0 - tile_ssim) + l1
            tiles.append(
                TileError(
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    ssim=round(tile_ssim, 4),
                    l1_delta=round(l1, 4),
                    error_score=round(err, 4),
                )
            )

    tiles.sort(key=lambda t: (-t.error_score, t.y1, t.x1))
    return tiles


def crop_tile_pair(
    original_img: Image.Image,
    rendered_img: Image.Image,
    tile: TileError,
    pad_px: int = 24,
) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int]]:
    """Crop `(original_crop, rendered_crop)` with `pad_px` context padding."""
    w, h = original_img.size
    cx1 = max(0, tile.x1 - pad_px)
    cy1 = max(0, tile.y1 - pad_px)
    cx2 = min(w, tile.x2 + pad_px)
    cy2 = min(h, tile.y2 + pad_px)
    orig_crop = original_img.convert("RGB").crop((cx1, cy1, cx2, cy2))
    rend_rgb = rendered_img.convert("RGB")
    if rend_rgb.size != original_img.size:
        rend_rgb = rend_rgb.resize(original_img.size, Image.Resampling.BILINEAR)
    rend_crop = rend_rgb.crop((cx1, cy1, cx2, cy2))
    return orig_crop, rend_crop, (cx1, cy1, cx2, cy2)


def _walk_nodes(
    node: dict[str, Any],
    parent: Optional[dict[str, Any]] = None,
) -> list[tuple[dict[str, Any], Optional[dict[str, Any]]]]:
    out: list[tuple[dict[str, Any], Optional[dict[str, Any]]]] = [(node, parent)]
    for ch in node.get("children") or []:
        if isinstance(ch, dict):
            out.extend(_walk_nodes(ch, node))
    return out


def _collect_nodes_in_box(
    root: dict[str, Any],
    box: tuple[int, int, int, int],
) -> list[dict[str, Any]]:
    bx1, by1, bx2, by2 = box
    summaries: list[dict[str, Any]] = []
    for node, parent in _walk_nodes(root):
        nb = node.get("bounds")
        if not isinstance(nb, dict):
            continue
        nx1 = float(nb.get("x", 0.0))
        ny1 = float(nb.get("y", 0.0))
        nx2 = nx1 + float(nb.get("width", 0.0))
        ny2 = ny1 + float(nb.get("height", 0.0))
        if nx2 < bx1 or nx1 > bx2 or ny2 < by1 or ny1 > by2:
            continue
        summaries.append(
            {
                "id": node.get("id"),
                "parent_id": parent.get("id") if isinstance(parent, dict) else None,
                "type": node.get("type"),
                "name": node.get("name"),
                "bounds": nb,
                "fills": node.get("fills"),
                "strokes": node.get("strokes"),
                "cornerRadius": node.get("cornerRadius"),
                "color": node.get("color"),
            }
        )
    return summaries[:24]


def apply_ir_patch(
    ir_doc: dict[str, Any],
    patch: IRPatch,
) -> tuple[dict[str, Any], Optional[str]]:
    """
    Apply a single JSON IR patch (`update_style`, `update_bounds`, `add_node`,
    `remove_node`, `reparent_node`) on a deep copy of `ir_doc`.
    Returns `(patched_doc, affected_node_id)` or `(ir_doc, None)` if invalid.
    """
    candidate = copy.deepcopy(ir_doc)
    root = candidate.get("root")
    if not isinstance(root, dict):
        return ir_doc, None

    pairs = _walk_nodes(root)
    by_id: dict[str, tuple[dict[str, Any], Optional[dict[str, Any]]]] = {
        str(n.get("id")): (n, p)
        for n, p in pairs
        if isinstance(n.get("id"), str) and n.get("id")
    }

    if patch.op == "update_style":
        if not patch.node_id or patch.node_id not in by_id or not patch.updates:
            return ir_doc, None
        target, _ = by_id[patch.node_id]
        allowed_style_keys = {
            "fills",
            "strokes",
            "cornerRadius",
            "opacity",
            "visible",
            "effects",
            "color",
            "fontSize",
            "fontWeight",
            "fontFamily",
            "textAlignHorizontal",
            "layoutMode",
            "itemSpacing",
            "padding",
        }
        changed = False
        for k, v in patch.updates.items():
            if k in allowed_style_keys:
                target[k] = v
                changed = True
        return (candidate, patch.node_id) if changed else (ir_doc, None)

    if patch.op == "update_bounds":
        if not patch.node_id or patch.node_id not in by_id or not patch.updates:
            return ir_doc, None
        target, _ = by_id[patch.node_id]
        bounds = target.get("bounds")
        if not isinstance(bounds, dict):
            return ir_doc, None
        changed = False
        for axis in ("x", "y", "width", "height"):
            if axis in patch.updates:
                val = float(patch.updates[axis])
                if axis in ("width", "height"):
                    val = max(1.0, val)
                bounds[axis] = round(val, 2)
                changed = True
        return (candidate, patch.node_id) if changed else (ir_doc, None)

    if patch.op == "add_node":
        if not isinstance(patch.node, dict) or not patch.node.get("id"):
            return ir_doc, None
        new_id = str(patch.node["id"])
        if new_id in by_id:
            return ir_doc, None
        parent_id = patch.parent_id or str(root.get("id", "root"))
        parent_entry = by_id.get(parent_id)
        parent = parent_entry[0] if parent_entry else root
        if parent.get("type") != "FRAME":
            parent = root
        children = parent.setdefault("children", [])
        if not isinstance(children, list):
            return ir_doc, None
        new_node = copy.deepcopy(patch.node)
        if parent.get("layoutMode", "NONE") != "NONE" and "layoutPositioning" not in new_node:
            new_node["layoutPositioning"] = "ABSOLUTE"
        if new_node.get("type") == "IMAGE":
            asset_id = str(new_node.get("assetId") or f"asset-{new_id}")
            new_node["assetId"] = asset_id
            nb = new_node.get("bounds") or {}
            assets = candidate.setdefault("assets", {})
            if isinstance(assets, dict) and asset_id not in assets:
                assets[asset_id] = {
                    "id": asset_id,
                    "type": "IMAGE",
                    "uri": f"crop://{asset_id}",
                    "mimeType": "image/png",
                    "width": max(1.0, float(nb.get("width", 16.0))),
                    "height": max(1.0, float(nb.get("height", 16.0))),
                }
        children.append(new_node)
        return candidate, new_id

    if patch.op == "remove_node":
        if not patch.node_id or patch.node_id == root.get("id") or patch.node_id not in by_id:
            return ir_doc, None
        _, parent = by_id[patch.node_id]
        if parent is None:
            return ir_doc, None
        children = parent.get("children")
        if not isinstance(children, list):
            return ir_doc, None
        parent["children"] = [c for c in children if c.get("id") != patch.node_id]
        return candidate, patch.node_id

    if patch.op == "reparent_node":
        if (
            not patch.node_id
            or not patch.parent_id
            or patch.node_id == root.get("id")
            or patch.node_id == patch.parent_id
            or patch.node_id not in by_id
            or patch.parent_id not in by_id
        ):
            return ir_doc, None
        node, old_parent = by_id[patch.node_id]
        new_parent, _ = by_id[patch.parent_id]
        if old_parent is None or new_parent.get("type") != "FRAME":
            return ir_doc, None
        # Prevent cycles (cannot reparent into own descendant)
        if any(desc.get("id") == patch.parent_id for desc, _ in _walk_nodes(node)):
            return ir_doc, None
        old_children = old_parent.get("children")
        if not isinstance(old_children, list):
            return ir_doc, None
        old_parent["children"] = [c for c in old_children if c.get("id") != patch.node_id]
        new_parent.setdefault("children", []).append(node)
        return candidate, patch.node_id

    return ir_doc, None


def _encode_png_b64(img: Image.Image) -> str:
    buf = BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_vlm_patches(raw_text: str) -> list[IRPatch]:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    first = cleaned.find("[")
    last = cleaned.rfind("]")
    if first != -1 and last > first:
        cleaned = cleaned[first : last + 1]
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        return []
    if isinstance(data, dict) and isinstance(data.get("patches"), list):
        data = data["patches"]
    if not isinstance(data, list):
        return []
    patches: list[IRPatch] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            patches.append(IRPatch.model_validate(item))
        except Exception:
            continue
    return patches


def _rgb_vec_to_hex(rgb: np.ndarray) -> str:
    r = max(0, min(255, int(round(float(rgb[0])))))
    g = max(0, min(255, int(round(float(rgb[1])))))
    b = max(0, min(255, int(round(float(rgb[2])))))
    return f"#{r:02X}{g:02X}{b:02X}"


def propose_deterministic_tile_patches(
    orig_crop: Image.Image,
    rend_crop: Image.Image,
    crop_box: tuple[int, int, int, int],
    local_nodes: list[dict[str, Any]],
) -> list[IRPatch]:
    """
    100% deterministic, offline mathematical tile-residual patch proposer
    (zero LLMs, zero network calls).

    Inspects pixel residuals between `orig_crop` and `rend_crop` inside
    `crop_box` to propose targeted style/geometry fixes (false stroke removal,
    interior solid-fill correction, corner-radius refinement) and bounded
    cropped `IMAGE` recovery for unrepresented multi-color visual graphics
    without ever covering editable `TEXT` or `VECTOR` layers.
    """
    orig_arr = np.asarray(orig_crop.convert("RGB"), dtype=np.float32)
    rend_arr = np.asarray(rend_crop.convert("RGB"), dtype=np.float32)
    if orig_arr.shape != rend_arr.shape or orig_arr.size == 0:
        return []

    ch, cw, _ = orig_arr.shape
    cx1, cy1, _cx2, _cy2 = crop_box
    diff_mag = np.linalg.norm(orig_arr - rend_arr, axis=2)
    patches: list[IRPatch] = []

    # Precompute child boxes per node so parent fills never sample child pixels
    all_boxes: list[tuple[str, str, int, int, int, int]] = []
    for n in local_nodes:
        nid = str(n.get("id") or "")
        ntype = str(n.get("type") or "")
        nb = n.get("bounds")
        if not nid or not isinstance(nb, dict):
            continue
        lx1 = int(round(float(nb.get("x", 0.0)))) - cx1
        ly1 = int(round(float(nb.get("y", 0.0)))) - cy1
        lx2 = lx1 + int(round(float(nb.get("width", 0.0))))
        ly2 = ly1 + int(round(float(nb.get("height", 0.0))))
        all_boxes.append((nid, ntype, lx1, ly1, lx2, ly2))

    # 1. Inspect existing FRAME / IMAGE nodes for false strokes, fill drift, or corner radius mismatch
    for n in local_nodes:
        nid = str(n.get("id") or "")
        ntype = str(n.get("type") or "")
        nb = n.get("bounds")
        if not nid or nid == "root" or not isinstance(nb, dict):
            continue
        bw = float(nb.get("width", 0.0))
        bh = float(nb.get("height", 0.0))
        if bw < 10.0 or bh < 10.0:
            continue
        lx1 = int(round(float(nb.get("x", 0.0)))) - cx1
        ly1 = int(round(float(nb.get("y", 0.0)))) - cy1
        lx2 = lx1 + int(round(bw))
        ly2 = ly1 + int(round(bh))

        ix1, iy1 = max(0, lx1), max(0, ly1)
        ix2, iy2 = min(cw, lx2), min(ch, ly2)
        if ix2 - ix1 < 8 or iy2 - iy1 < 8:
            continue

        # 1a. Strip false perimeter strokes when border diff significantly exceeds interior diff
        strokes = n.get("strokes")
        if ntype == "FRAME" and isinstance(strokes, list) and len(strokes) > 0:
            sub_d = diff_mag[iy1:iy2, ix1:ix2]
            if sub_d.shape[0] >= 8 and sub_d.shape[1] >= 8:
                perim = np.concatenate(
                    [sub_d[0, :], sub_d[-1, :], sub_d[1:-1, 0], sub_d[1:-1, -1]]
                )
                core = sub_d[2:-2, 2:-2].reshape(-1)
                if core.size > 0 and float(np.mean(perim)) > float(np.mean(core)) + 16.0:
                    patches.append(
                        IRPatch(op="update_style", node_id=nid, updates={"strokes": []})
                    )

        # 1b. Refine solid FRAME fill when uncovered interior is uniform in original but mismatched in render
        fills = n.get("fills")
        if (
            ntype == "FRAME"
            and isinstance(fills, list)
            and len(fills) == 1
            and isinstance(fills[0], dict)
            and fills[0].get("type") == "SOLID"
        ):
            ins = min(4, (iy2 - iy1) // 4, (ix2 - ix1) // 4)
            sy1, sy2 = iy1 + ins, iy2 - ins
            sx1, sx2 = ix1 + ins, ix2 - ins
            if sy2 - sy1 >= 4 and sx2 - sx1 >= 4:
                free_mask = np.ones((sy2 - sy1, sx2 - sx1), dtype=bool)
                node_area = max(1.0, bw * bh)
                for oid, _ot, ox1, oy1, ox2, oy2 in all_boxes:
                    if oid == nid:
                        continue
                    o_area = float(max(0, ox2 - ox1) * max(0, oy2 - oy1))
                    if o_area >= node_area * 0.92:
                        continue
                    mx1 = max(0, ox1 - sx1 - 2)
                    my1 = max(0, oy1 - sy1 - 2)
                    mx2 = min(sx2 - sx1, ox2 - sx1 + 2)
                    my2 = min(sy2 - sy1, oy2 - sy1 + 2)
                    if mx2 > mx1 and my2 > my1:
                        free_mask[my1:my2, mx1:mx2] = False
                orig_sub = orig_arr[sy1:sy2, sx1:sx2][free_mask]
                rend_sub = rend_arr[sy1:sy2, sx1:sx2][free_mask]
                if orig_sub.shape[0] >= 20:
                    orig_std = float(np.mean(np.std(orig_sub, axis=0)))
                    med_orig = np.median(orig_sub, axis=0)
                    med_rend = np.median(rend_sub, axis=0)
                    if orig_std < 18.0 and float(np.linalg.norm(med_orig - med_rend)) >= 14.0:
                        patches.append(
                            IRPatch(
                                op="update_style",
                                node_id=nid,
                                updates={
                                    "fills": [
                                        {"type": "SOLID", "color": _rgb_vec_to_hex(med_orig)}
                                    ]
                                },
                            )
                        )

        # 1c. Corner radius refinement when 4 corners are visible in crop and show localized residual
        if (
            ntype in ("FRAME", "IMAGE")
            and lx1 >= 0
            and ly1 >= 0
            and lx2 <= cw
            and ly2 <= ch
            and min(bw, bh) >= 18.0
        ):
            csz = min(8, int(min(bw, bh) // 3))
            if csz >= 3:
                c_err = 0.25 * (
                    float(np.mean(diff_mag[ly1 : ly1 + csz, lx1 : lx1 + csz]))
                    + float(np.mean(diff_mag[ly1 : ly1 + csz, lx2 - csz : lx2]))
                    + float(np.mean(diff_mag[ly2 - csz : ly2, lx1 : lx1 + csz]))
                    + float(np.mean(diff_mag[ly2 - csz : ly2, lx2 - csz : lx2]))
                )
                if c_err >= 22.0:
                    cur_r = n.get("cornerRadius")
                    cur_rf = float(cur_r) if isinstance(cur_r, (int, float)) else 0.0
                    half_min = round(min(bw, bh) / 2.0, 1)
                    cand_radii = [0.0, 8.0, 12.0, 16.0, 20.0, half_min]
                    best_r: Optional[float] = None
                    best_dist = 999.0
                    # Pick candidate radius distinct from cur_rf; convergent_refine SSIM-gates acceptance
                    for cr in cand_radii:
                        if abs(cr - cur_rf) < 2.5 or cr > half_min + 0.5:
                            continue
                        if abs(cr - min(half_min, c_err * 0.35)) < best_dist:
                            best_dist = abs(cr - min(half_min, c_err * 0.35))
                            best_r = cr
                    if best_r is not None:
                        patches.append(
                            IRPatch(
                                op="update_style",
                                node_id=nid,
                                updates={"cornerRadius": best_r},
                            )
                        )

    # 2. Recover unrepresented high-variance visual/artwork blobs without touching TEXT/VECTOR/IMAGE
    protected = np.zeros((ch, cw), dtype=bool)
    for _nid, ntype, lx1, ly1, lx2, ly2 in all_boxes:
        if ntype in ("TEXT", "VECTOR", "IMAGE"):
            px1, py1 = max(0, lx1 - 3), max(0, ly1 - 3)
            px2, py2 = min(cw, lx2 + 3), min(ch, ly2 + 3)
            if px2 > px1 and py2 > py1:
                protected[py1:py2, px1:px2] = True

    hot_mask = (diff_mag >= 38.0) & (~protected)
    if int(np.count_nonzero(hot_mask)) >= 144:
        ys, xs = np.nonzero(hot_mask)
        bx1, by1 = int(xs.min()), int(ys.min())
        bx2, by2 = int(xs.max()) + 1, int(ys.max()) + 1
        bw_b, bh_b = bx2 - bx1, by2 - by1
        fill_density = float(np.count_nonzero(hot_mask[by1:by2, bx1:bx2])) / max(
            1.0, float(bw_b * bh_b)
        )
        # Ensure recovered region does not overlap protected text/vector layers
        overlap_prot = float(np.mean(protected[by1:by2, bx1:bx2]))
        if (
            bw_b >= 14
            and bh_b >= 14
            and (max(bw_b, bh_b) / max(1.0, float(min(bw_b, bh_b)))) <= 7.5
            and fill_density >= 0.25
            and overlap_prot <= 0.08
        ):
            blob_orig = orig_arr[by1:by2, bx1:bx2]
            if float(np.mean(np.std(blob_orig, axis=(0, 1)))) >= 18.0:
                gx = float(cx1 + bx1)
                gy = float(cy1 + by1)
                gw = float(bw_b)
                gh = float(bh_b)
                # Find tightest enclosing FRAME in local_nodes (defaulting to root)
                parent_id = "root"
                best_p_area = float("inf")
                for n in local_nodes:
                    if n.get("type") != "FRAME" or not isinstance(n.get("bounds"), dict):
                        continue
                    pb = n["bounds"]
                    px = float(pb.get("x", 0.0))
                    py = float(pb.get("y", 0.0))
                    pw = float(pb.get("width", 0.0))
                    ph = float(pb.get("height", 0.0))
                    if gx >= px - 2 and gy >= py - 2 and gx + gw <= px + pw + 2 and gy + gh <= py + ph + 2:
                        area = pw * ph
                        if area < best_p_area and isinstance(n.get("id"), str):
                            best_p_area = area
                            parent_id = str(n["id"])
                rec_id = f"recovered-visual-{int(gx)}-{int(gy)}"
                asset_id = f"asset-{rec_id}"
                patches.append(
                    IRPatch(
                        op="add_node",
                        parent_id=parent_id,
                        node={
                            "id": rec_id,
                            "name": "Visual Graphic",
                            "type": "IMAGE",
                            "bounds": {"x": gx, "y": gy, "width": gw, "height": gh},
                            "cropBox": {"x": gx, "y": gy, "width": gw, "height": gh},
                            "assetId": asset_id,
                            "scaleMode": "FILL",
                            "visible": True,
                            "opacity": 1.0,
                        },
                    )
                )

    return patches[:6]


def propose_hybrid_tile_patches(
    orig_crop: Image.Image,
    rend_crop: Image.Image,
    crop_box: tuple[int, int, int, int],
    local_nodes: list[dict[str, Any]],
) -> list[IRPatch]:
    """
    Hybrid proposer combining 100% deterministic sub-pixel math patches first,
    followed by VLM semantic/structural patches for complex edge cases.
    """
    det_patches = propose_deterministic_tile_patches(
        orig_crop, rend_crop, crop_box, local_nodes
    )
    vlm_patches = query_vlm_tile_patches(
        orig_crop, rend_crop, crop_box, local_nodes
    )
    return [*det_patches, *vlm_patches]


_DEAD_LOCAL_VLM_UNTIL: dict[str, float] = {}


def _local_vlm_reachable(base_url: str, probe_timeout: float = 0.25) -> bool:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").strip().lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return True
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    key = f"{host}:{port}"
    now = time.monotonic()
    until = _DEAD_LOCAL_VLM_UNTIL.get(key)
    if until is not None and now < until:
        return False
    try:
        with socket.create_connection((host, port), timeout=probe_timeout):
            _DEAD_LOCAL_VLM_UNTIL.pop(key, None)
            return True
    except OSError:
        _DEAD_LOCAL_VLM_UNTIL[key] = now + 5.0
        return False


def query_vlm_tile_patches(
    orig_crop: Image.Image,
    rend_crop: Image.Image,
    crop_box: tuple[int, int, int, int],
    local_nodes: list[dict[str, Any]],
) -> list[IRPatch]:
    """
    Prompt local `Qwen2.5-VL` with `(orig_crop, rend_crop)` and the local IR
    nodes overlapping `crop_box` to propose targeted JSON IR patches.
    Returns `[]` gracefully when the local VLM server is unavailable or disabled.
    """
    vlm_url, vlm_model, timeout_sec, enabled = _resolve_vlm_endpoint()
    if not enabled or not _local_vlm_reachable(vlm_url):
        return []

    prompt = (
        "Compare image 1 (original screenshot crop) and image 2 (current IR render crop) "
        f"for canvas region [x1={crop_box[0]}, y1={crop_box[1]}, x2={crop_box[2]}, y2={crop_box[3]}].\n"
        f"Existing IR nodes in this region:\n{json.dumps(local_nodes, ensure_ascii=False)}\n\n"
        "Output ONLY a JSON array of targeted IR patches to make the render match the original.\n"
        "Allowed patch ops: update_style, update_bounds, add_node, remove_node, reparent_node.\n"
        'Example: [{"op":"update_style","node_id":"card-1","updates":{"fills":[{"type":"SOLID","color":"#1E293B"}]}}]\n'
        "If no fix is needed, output []."
    )

    payload = {
        "model": vlm_model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_encode_png_b64(orig_crop)}"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{_encode_png_b64(rend_crop)}"},
                    },
                ],
            }
        ],
    }

    try:
        with httpx.Client(timeout=timeout_sec) as client:
            resp = client.post(f"{vlm_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return []
        content = str(choices[0].get("message", {}).get("content", ""))
        return _parse_vlm_patches(content)
    except Exception:
        return []


def _render_with_optional_original(
    renderer: PreviewRenderer,
    ir_doc: dict[str, Any],
    original_img: Image.Image,
) -> Image.Image:
    try:
        return renderer.render(ir_doc, original_image=original_img)
    except TypeError:
        return renderer.render(ir_doc)


def convergent_refine(
    original_img: Image.Image,
    ir_doc: dict[str, Any],
    *,
    max_iters: int = 3,
    target_ssim: float = 0.97,
    tile_size: int = 64,
    pad_px: int = 24,
    top_k_tiles: int = 5,
    min_ssim_gain: float = 0.001,
    renderer: Optional[PreviewRenderer] = None,
    patch_proposer: Optional[PatchProposer] = None,
) -> RefineResult:
    """
    SSIM-gated convergent render-and-refine loop:
      1. Render `ir_doc` locally using `visual_verifier/renderer.py`.
      2. Compute global SSIM and a 64x64 tile-level perceptual error map.
      3. Stop early if `global_ssim >= target_ssim`.
      4. Select the top 3-5 highest-error tiles, crop `(orig, rendered)` with
         24px context padding, and prompt local `Qwen2.5-VL` for JSON IR patches.
      5. Apply each patch, re-render, and commit ONLY if
         `new_ssim > old_ssim + 0.001` (otherwise roll back automatically).
    """
    active_renderer = renderer or PillowPreviewRenderer()
    proposer = patch_proposer or query_vlm_tile_patches
    orig_rgb = original_img.convert("RGB")

    current_doc = copy.deepcopy(ir_doc)
    rendered_img = _render_with_optional_original(active_renderer, current_doc, orig_rgb)
    initial_ssim = compute_ssim(orig_rgb, rendered_img)
    current_ssim = initial_ssim

    applied_node_ids: list[str] = []
    applied_patches = 0
    rolled_back_patches = 0
    iterations = 0

    for _it in range(max(0, int(max_iters))):
        if current_ssim >= target_ssim:
            break

        iterations += 1
        tiles = compute_tile_error_map(orig_rgb, rendered_img, tile_size=tile_size)
        hot_tiles = [t for t in tiles if t.error_score > 0.01][: max(1, min(5, int(top_k_tiles)))]
        if not hot_tiles:
            break

        iter_improved = False
        for tile in hot_tiles:
            if current_ssim >= target_ssim:
                break
            orig_crop, rend_crop, crop_box = crop_tile_pair(
                orig_rgb, rendered_img, tile, pad_px=pad_px
            )
            root = current_doc.get("root")
            local_nodes = _collect_nodes_in_box(root, crop_box) if isinstance(root, dict) else []
            patches = proposer(orig_crop, rend_crop, crop_box, local_nodes)
            for patch in patches:
                candidate_doc, affected_id = apply_ir_patch(current_doc, patch)
                if affected_id is None:
                    continue
                cand_img = _render_with_optional_original(active_renderer, candidate_doc, orig_rgb)
                new_ssim = compute_ssim(orig_rgb, cand_img)
                if new_ssim > current_ssim + min_ssim_gain:
                    current_doc = candidate_doc
                    rendered_img = cand_img
                    current_ssim = new_ssim
                    applied_patches += 1
                    if affected_id not in applied_node_ids:
                        applied_node_ids.append(affected_id)
                    iter_improved = True
                else:
                    rolled_back_patches += 1

        if not iter_improved:
            break

    return RefineResult(
        ir_doc=current_doc,
        initial_ssim=round(initial_ssim, 4),
        final_ssim=round(current_ssim, 4),
        iterations=iterations,
        applied_node_ids=applied_node_ids,
        applied_patches=applied_patches,
        rolled_back_patches=rolled_back_patches,
    )
