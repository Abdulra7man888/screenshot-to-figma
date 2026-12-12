from __future__ import annotations

from collections import deque
from typing import Any, Optional

import cv2  # type: ignore[import-not-found]
import numpy as np
from PIL import Image


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r = max(0, min(255, int(round(float(rgb[0])))))
    g = max(0, min(255, int(round(float(rgb[1])))))
    b = max(0, min(255, int(round(float(rgb[2])))))
    return f"#{r:02X}{g:02X}{b:02X}"


def _estimate_dpi_scale(w: int, h: int) -> float:
    if h > w * 1.4 and w >= 700:
        return max(1.0, min(4.0, w / 430.0))
    if w >= 2400 and h >= 1400:
        return max(1.0, min(3.0, w / 1440.0))
    return 1.0


def _node_box(node: dict[str, Any]) -> tuple[float, float, float, float]:
    b = node.get("bounds") or {}
    x = float(b.get("x", 0.0))
    y = float(b.get("y", 0.0))
    w = float(b.get("width", 0.0))
    h = float(b.get("height", 0.0))
    return (x, y, x + w, y + h)


def _walk_with_parents(
    node: dict[str, Any],
    parent: Optional[dict[str, Any]] = None,
) -> list[tuple[dict[str, Any], Optional[dict[str, Any]]]]:
    out: list[tuple[dict[str, Any], Optional[dict[str, Any]]]] = [(node, parent)]
    for ch in node.get("children") or []:
        if isinstance(ch, dict):
            out.extend(_walk_with_parents(ch, node))
    return out


def _find_smallest_enclosing_frame(
    root: dict[str, Any],
    x: float,
    y: float,
    w: float,
    h: float,
) -> dict[str, Any]:
    cx, cy = x + w / 2.0, y + h / 2.0
    best = root
    best_area = float("inf")
    for node, _ in _walk_with_parents(root):
        if node.get("type") != "FRAME":
            continue
        nx1, ny1, nx2, ny2 = _node_box(node)
        area = max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1)
        if nx1 <= cx <= nx2 and ny1 <= cy <= ny2 and nx2 - nx1 >= w and ny2 - ny1 >= h:
            if area < best_area:
                best = node
                best_area = area
    return best


def _make_frame_node(
    node_id: str,
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_hex: str,
    corner_radius: float = 0.0,
    stroke_hex: Optional[str] = None,
    parent_layout_mode: str = "NONE",
) -> dict[str, Any]:
    frame: dict[str, Any] = {
        "id": node_id,
        "name": name,
        "type": "FRAME",
        "bounds": {
            "x": round(x, 2),
            "y": round(y, 2),
            "width": round(max(1.0, w), 2),
            "height": round(max(1.0, h), 2),
        },
        "visible": True,
        "opacity": 1.0,
        "layoutMode": "NONE",
        "fills": [{"type": "SOLID", "color": fill_hex}],
        "children": [],
    }
    if corner_radius > 0:
        frame["cornerRadius"] = round(corner_radius, 2)
    if stroke_hex and stroke_hex.upper() != fill_hex.upper():
        frame["strokes"] = [{"color": stroke_hex, "weight": 1, "align": "INSIDE"}]
    if parent_layout_mode != "NONE":
        frame["layoutPositioning"] = "ABSOLUTE"
    return frame


def _recover_missing_text_pills(
    orig_arr: np.ndarray,
    rend_arr: np.ndarray,
    root: dict[str, Any],
    dpi_scale: float,
    recovered_ids: list[str],
) -> None:
    """
    Detect subtle missing pill/badge backgrounds directly behind TEXT nodes
    (e.g. 'Over' dark-red badge in Spending Analytics, '98,410.50' dark-green
    price pill in Order Book) by comparing the immediate 2-4px ring around each
    text node in `orig_arr` vs `rend_arr` and flood-filling the pill extent.
    """
    img_h, img_w = orig_arr.shape[:2]
    all_pairs = _walk_with_parents(root)
    idx_counter = 0

    for node, parent in all_pairs:
        if node.get("type") != "TEXT" or parent is None:
            continue
        chars = str(node.get("characters", "")).strip()
        if not chars or len(chars) > 24:
            continue
        tx1, ty1, tx2, ty2 = _node_box(node)
        tw, th = tx2 - tx1, ty2 - ty1
        if tw < 12 or th < 8 or tw > 220 * dpi_scale or th > 48 * dpi_scale:
            continue

        px1, py1, px2, py2 = _node_box(parent)
        p_area = max(1.0, (px2 - px1) * (py2 - py1))
        # Skip text that is already tightly wrapped inside its own pill/button frame
        if p_area < (tw * th) * 5.0:
            continue

        # Sample a 3px ring just outside the text box
        r_pad = max(2, int(round(3 * dpi_scale)))
        rx1 = max(0, int(round(tx1)) - r_pad)
        ry1 = max(0, int(round(ty1)) - r_pad)
        rx2 = min(img_w, int(round(tx2)) + r_pad)
        ry2 = min(img_h, int(round(ty2)) + r_pad)
        ix1 = max(0, int(round(tx1)))
        iy1 = max(0, int(round(ty1)))
        ix2 = min(img_w, int(round(tx2)))
        iy2 = min(img_h, int(round(ty2)))
        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            continue

        ring_mask = np.ones((ry2 - ry1, rx2 - rx1), dtype=bool)
        ring_mask[iy1 - ry1 : iy2 - ry1, ix1 - rx1 : ix2 - rx1] = False
        if int(np.count_nonzero(ring_mask)) < 12:
            continue

        orig_ring = orig_arr[ry1:ry2, rx1:rx2][ring_mask]
        rend_ring = rend_arr[ry1:ry2, rx1:rx2][ring_mask]
        orig_med = np.median(orig_ring, axis=0)
        rend_med = np.median(rend_ring, axis=0)

        # Require uniform contrasting pill surface in orig vs rendered (tolerant
        # of a thin contrasting border intersecting the outer edge of the ring).
        if float(np.median(np.linalg.norm(orig_ring - orig_med, axis=1))) > 18.0:
            continue
        diff_ring = np.linalg.norm(orig_ring - rend_ring, axis=1)
        if float(np.mean(diff_ring >= 22.0)) < 0.65:
            continue
        if float(np.linalg.norm(orig_med - rend_med)) < 22.0:
            continue

        # Flood-fill outward from the text perimeter within a bounded pill window
        max_px = max(16, int(round(28 * dpi_scale)))
        max_py = max(8, int(round(14 * dpi_scale)))
        wx1 = max(0, ix1 - max_px)
        wy1 = max(0, iy1 - max_py)
        wx2 = min(img_w, ix2 + max_px)
        wy2 = min(img_h, iy2 + max_py)
        win = orig_arr[wy1:wy2, wx1:wx2]
        wh, ww = win.shape[:2]

        sim_mask = np.linalg.norm(win - orig_med, axis=2) <= 18.0
        # Allow text interior pixels so flood-fill bridges across glyph strokes
        sim_mask[iy1 - wy1 : iy2 - wy1, ix1 - wx1 : ix2 - wx1] = True

        # Connected component containing the text center
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
            sim_mask.astype(np.uint8) * 255
        )
        seed_y = max(0, min(wh - 1, (iy1 + iy2) // 2 - wy1))
        seed_x = max(0, min(ww - 1, (ix1 + ix2) // 2 - wx1))
        lbl = int(labels[seed_y, seed_x])
        if lbl <= 0:
            continue

        bx = int(stats[lbl, cv2.CC_STAT_LEFT]) + wx1
        by = int(stats[lbl, cv2.CC_STAT_TOP]) + wy1
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        # Verify bounded compact pill (must not have leaked into the whole card,
        # flush with canvas edges, or span >= 40% of the canvas width!)
        if bw > tw + max_px * 1.85 or bh > th * 2.65 or bw < tw + 4 or bh < th + 4:
            continue
        if bx <= 1 or (bx + bw) >= img_w - 1 or bw >= img_w * 0.40:
            continue
        if area < int(bw * bh * 0.68):
            continue

        # Horizontal continuity check: sample 8px left and 8px right of the
        # flood-filled bounds; if orig_arr still matches orig_med (<= 14.0 RGB),
        # reject as a full row/diff/tab strip rather than a bounded pill.
        probe_w = max(4, int(round(8 * dpi_scale)))
        my1 = by + max(1, bh // 4)
        my2 = max(my1 + 1, by + bh - max(1, bh // 4))
        left_x1 = max(0, bx - probe_w)
        right_x2 = min(img_w, bx + bw + probe_w)
        if bx - left_x1 >= 2:
            left_strip = orig_arr[my1:my2, left_x1:bx].reshape(-1, 3)
            if (
                left_strip.size > 0
                and float(np.linalg.norm(np.median(left_strip, axis=0) - orig_med)) <= 14.0
            ):
                continue
        if right_x2 - (bx + bw) >= 2:
            right_strip = orig_arr[my1:my2, bx + bw : right_x2].reshape(-1, 3)
            if (
                right_strip.size > 0
                and float(np.linalg.norm(np.median(right_strip, axis=0) - orig_med)) <= 14.0
            ):
                continue

        # Check 1-2px outer rim for a crisp contrasting pill border (e.g. green border on 98,410.50)
        stroke_hex: Optional[str] = None
        if bx >= 1 and by >= 1 and bx + bw + 1 <= img_w and by + bh + 1 <= img_h:
            rim = np.concatenate(
                [
                    orig_arr[by : by + 2, bx : bx + bw].reshape(-1, 3),
                    orig_arr[by + bh - 2 : by + bh, bx : bx + bw].reshape(-1, 3),
                    orig_arr[by : by + bh, bx : bx + 2].reshape(-1, 3),
                    orig_arr[by : by + bh, bx + bw - 2 : bx + bw].reshape(-1, 3),
                ],
                axis=0,
            )
            rim_d = np.linalg.norm(rim - orig_med, axis=1)
            rim_rend = np.linalg.norm(rim - rend_med, axis=1)
            distinct_rim = (rim_d >= 16.0) & (rim_rend >= 16.0)
            if float(np.mean(distinct_rim)) >= 0.35:
                stroke_hex = _rgb_to_hex(np.median(rim[distinct_rim], axis=0))

        pill_id = f"res-pill-{idx_counter}"
        idx_counter += 1
        pill_frame = _make_frame_node(
            node_id=pill_id,
            name=f"{chars} Pill",
            x=float(bx),
            y=float(by),
            w=float(bw),
            h=float(bh),
            fill_hex=_rgb_to_hex(orig_med),
            corner_radius=round(min(bw, bh) / 2.0, 2),
            stroke_hex=stroke_hex,
            parent_layout_mode="NONE",
        )
        if node.get("layoutPositioning") == "ABSOLUTE":
            pill_frame["layoutPositioning"] = "ABSOLUTE"
        pill_frame["layoutMode"] = "HORIZONTAL"
        pill_frame["primaryAxisAlignItems"] = "CENTER"
        pill_frame["counterAxisAlignItems"] = "CENTER"
        pad_x = max(0.0, round((float(bw) - tw) / 2.0, 2))
        pad_y = max(0.0, round((float(bh) - th) / 2.0, 2))
        pill_frame["padding"] = {
            "top": pad_y,
            "right": pad_x,
            "bottom": pad_y,
            "left": pad_x,
        }
        node.pop("layoutPositioning", None)
        pill_frame["children"] = [node]

        children = parent.get("children")
        if isinstance(children, list):
            try:
                pos = children.index(node)
                children[pos] = pill_frame
            except ValueError:
                children.insert(0, pill_frame)
            recovered_ids.append(pill_id)


def _recover_missing_icon_circles(
    orig_arr: np.ndarray,
    rend_arr: np.ndarray,
    root: dict[str, Any],
    dpi_scale: float,
    recovered_ids: list[str],
) -> None:
    """
    Detect subtle circular badge containers sitting behind icons (e.g. dark
    circular rings behind AWS Cloud, Blue Bottle Coffee, or Swap's 'x' close
    button) by probing radial annuli in `orig_arr` vs `rend_arr`.
    """
    img_h, img_w = orig_arr.shape[:2]
    all_pairs = _walk_with_parents(root)
    idx_counter = 0

    for node, parent in all_pairs:
        ntype = node.get("type")
        is_single_glyph_text = (
            ntype == "TEXT"
            and len(str(node.get("characters") or "").strip()) == 1
        )
        if (ntype != "VECTOR" and not is_single_glyph_text) or parent is None:
            continue
        ix1, iy1, ix2, iy2 = _node_box(node)
        iw, ih = ix2 - ix1, iy2 - iy1
        icon_dim = max(iw, ih)
        if icon_dim < 10 or icon_dim > 64 * dpi_scale:
            continue
        if not (0.40 <= (iw / max(ih, 1.0)) <= 2.1):
            continue

        px1, py1, px2, py2 = _node_box(parent)
        p_area = max(1.0, (px2 - px1) * (py2 - py1))
        min_parent_mult = 2.5 if is_single_glyph_text else 8.0
        if p_area < (icon_dim * icon_dim) * min_parent_mult:
            continue

        cx = 0.5 * (ix1 + ix2)
        cy = 0.5 * (iy1 + iy2)
        r_start = (
            max(int(round(icon_dim * 0.42)), 5)
            if is_single_glyph_text
            else max(int(round(icon_dim * 0.58)), 6)
        )
        r_max = min(int(round(icon_dim * 1.85)), int(round(48 * dpi_scale)))
        if (
            cx - r_max - 4 < 0
            or cy - r_max - 4 < 0
            or cx + r_max + 4 >= img_w
            or cy + r_max + 4 >= img_h
        ):
            continue

        # Sample a 36-point ring at r_start + pad to detect uniform circular badge fill
        r_probe = r_start + (max(1, int(round(1.5 * dpi_scale))) if is_single_glyph_text else max(2, int(round(2 * dpi_scale))))
        angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        xs_p = np.round(cx + r_probe * np.cos(angles)).astype(np.int32)
        ys_p = np.round(cy + r_probe * np.sin(angles)).astype(np.int32)

        orig_ring = orig_arr[ys_p, xs_p]
        rend_ring = rend_arr[ys_p, xs_p]
        orig_med = np.median(orig_ring, axis=0)
        rend_med = np.median(rend_ring, axis=0)

        if float(np.median(np.linalg.norm(orig_ring - orig_med, axis=1))) > 10.0:
            continue
        if float(np.linalg.norm(orig_med - rend_med)) < 8.0:
            continue
        if float(np.mean(np.linalg.norm(orig_ring - rend_ring, axis=1) >= 7.5)) < 0.72:
            continue

        # Expand radius outward until pixels transition back to the parent background
        r_outer = r_probe
        found_edge = False
        for r_cur in range(r_probe + 1, r_max + 1):
            xs_c = np.round(cx + r_cur * np.cos(angles)).astype(np.int32)
            ys_c = np.round(cy + r_cur * np.sin(angles)).astype(np.int32)
            ring_c = orig_arr[ys_c, xs_c]
            match_ratio = float(
                np.mean(np.linalg.norm(ring_c - orig_med, axis=1) <= 10.0)
            )
            if match_ratio >= 0.60:
                r_outer = r_cur
            else:
                # Confirm pixels just outside r_outer match rendered parent bg
                out_ratio = float(
                    np.mean(np.linalg.norm(ring_c - rend_med, axis=1) <= 12.0)
                )
                if out_ratio >= 0.55:
                    found_edge = True
                break

        min_expand = 1 if is_single_glyph_text else 2
        if not found_edge or r_outer < r_probe + min_expand:
            continue

        # Verify the 4 square corners outside the circle match parent bg (proves circle!)
        d_c = r_outer + 2
        corners = orig_arr[
            [int(round(cy - d_c)), int(round(cy - d_c)), int(round(cy + d_c)), int(round(cy + d_c))],
            [int(round(cx - d_c)), int(round(cx + d_c)), int(round(cx - d_c)), int(round(cx + d_c))],
        ]
        if float(np.mean(np.linalg.norm(corners - rend_med, axis=1) <= 12.0)) < 0.75:
            continue

        circ_id = f"res-circ-{idx_counter}"
        idx_counter += 1
        diam = float(r_outer * 2)
        circ_frame = _make_frame_node(
            node_id=circ_id,
            name="Icon Badge",
            x=cx - float(r_outer),
            y=cy - float(r_outer),
            w=diam,
            h=diam,
            fill_hex=_rgb_to_hex(orig_med),
            corner_radius=float(r_outer),
            parent_layout_mode=str(parent.get("layoutMode", "NONE")),
        )
        children = parent.get("children")
        if isinstance(children, list):
            try:
                pos = children.index(node)
                children.insert(pos, circ_frame)
            except ValueError:
                children.insert(0, circ_frame)
            recovered_ids.append(circ_id)


def _recover_missing_dots(
    orig_arr: np.ndarray,
    rend_arr: np.ndarray,
    root: dict[str, Any],
    dpi_scale: float,
    recovered_ids: list[str],
) -> None:
    """
    Recover tiny high-contrast circular dots missed by contour/OCR detectors
    (e.g. Swap numpad '.' decimal dot or active nav indicator dot) from the
    residual error map `Δ = ||orig - rend||`.
    """
    img_h, img_w = orig_arr.shape[:2]
    delta = np.linalg.norm(orig_arr - rend_arr, axis=2)

    # Mask out existing TEXT/VECTOR/IMAGE boxes + FRAME perimeter borders
    excl = np.zeros((img_h, img_w), dtype=bool)
    pad = max(4, int(round(4 * dpi_scale)))
    for node, _ in _walk_with_parents(root):
        ntype = node.get("type")
        x1, y1, x2, y2 = _node_box(node)
        ix1 = max(0, int(round(x1)) - pad)
        iy1 = max(0, int(round(y1)) - pad)
        ix2 = min(img_w, int(round(x2)) + pad)
        iy2 = min(img_h, int(round(y2)) + pad)
        if ntype in ("TEXT", "VECTOR", "IMAGE"):
            excl[iy1:iy2, ix1:ix2] = True
        elif ntype == "FRAME":
            bx1 = max(0, int(round(x1)))
            by1 = max(0, int(round(y1)))
            bx2 = min(img_w, int(round(x2)))
            by2 = min(img_h, int(round(y2)))
            bp = max(3, int(round(3 * dpi_scale)))
            excl[max(0, by1 - bp) : min(img_h, by1 + bp), bx1:bx2] = True
            excl[max(0, by2 - bp) : min(img_h, by2 + bp), bx1:bx2] = True
            excl[by1:by2, max(0, bx1 - bp) : min(img_w, bx1 + bp)] = True
            excl[by1:by2, max(0, bx2 - bp) : min(img_w, bx2 + bp)] = True

    dot_mask = (delta >= 48.0) & ~excl
    if int(np.count_nonzero(dot_mask)) == 0:
        return

    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(dot_mask.astype(np.uint8) * 255)
    min_d = max(4, int(round(3.5 * dpi_scale)))
    max_d = max(14, int(round(12 * dpi_scale)))
    idx_counter = 0

    # Collect circular FRAME nodes so corner-clip residuals from a rounded-square
    # icon misclassified as a circle (e.g. PulseAI blue logo) repair the frame's
    # cornerRadius instead of spawning 4 fake corner Indicator Dots.
    circular_frames: list[tuple[dict[str, Any], float, float, float, float, np.ndarray]] = []
    for node, _ in _walk_with_parents(root):
        if node.get("type") != "FRAME":
            continue
        cr = node.get("cornerRadius")
        x1, y1, x2, y2 = _node_box(node)
        fw, fh = x2 - x1, y2 - y1
        if (
            isinstance(cr, (int, float))
            and min(fw, fh) >= 16.0
            and float(cr) >= min(fw, fh) * 0.44
            and 0.8 <= (fw / max(fh, 1.0)) <= 1.25
        ):
            fills = node.get("fills") or []
            if fills and isinstance(fills[0], dict) and fills[0].get("type") == "SOLID":
                c = str(fills[0].get("color", "")).lstrip("#")
                if len(c) == 6:
                    frgb = np.array([int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)], dtype=np.float32)
                    circular_frames.append((node, x1, y1, x2, y2, frgb))

    corner_hits_by_frame: dict[str, tuple[dict[str, Any], int]] = {}
    deferred_dots: list[tuple[int, int, int, int, np.ndarray]] = []

    for lbl in range(1, n_lbl):
        dx = int(stats[lbl, cv2.CC_STAT_LEFT])
        dy = int(stats[lbl, cv2.CC_STAT_TOP])
        dw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        dh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if not (min_d <= dw <= max_d and min_d <= dh <= max_d):
            continue
        if not (0.68 <= (dw / max(float(dh), 1.0)) <= 1.45):
            continue
        if area < int(dw * dh * 0.52):
            continue

        patch = orig_arr[dy : dy + dh, dx : dx + dw]
        dot_px = patch[dot_mask[dy : dy + dh, dx : dx + dw]]
        if dot_px.size == 0:
            continue
        med = np.median(dot_px, axis=0)
        if float(np.median(np.linalg.norm(dot_px - med, axis=1))) > 36.0:
            continue

        dcx = dx + dw / 2.0
        dcy = dy + dh / 2.0
        matched_circ = False
        for cnode, cx1, cy1, cx2, cy2, frgb in circular_frames:
            if cx1 - 2.0 <= dcx <= cx2 + 2.0 and cy1 - 2.0 <= dcy <= cy2 + 2.0:
                if float(np.linalg.norm(med - frgb)) <= 36.0:
                    cid = str(cnode.get("id", ""))
                    prev = corner_hits_by_frame.get(cid)
                    corner_hits_by_frame[cid] = (cnode, (prev[1] if prev else 0) + 1)
                    matched_circ = True
                    break
        if not matched_circ:
            deferred_dots.append((dx, dy, dw, dh, med))

    # Heal rounded-square frames that were wrongly snapped to full circles
    for cid, (cnode, cnt) in corner_hits_by_frame.items():
        if cnt >= 2:
            x1, y1, x2, y2 = _node_box(cnode)
            cnode["cornerRadius"] = round(min(x2 - x1, y2 - y1) * 0.24, 1)
            recovered_ids.append(cid)

    for dx, dy, dw, dh, med in deferred_dots:
        parent = _find_smallest_enclosing_frame(root, float(dx), float(dy), float(dw), float(dh))
        dot_id = f"res-dot-{idx_counter}"
        idx_counter += 1
        dot_frame = _make_frame_node(
            node_id=dot_id,
            name="Indicator Dot",
            x=float(dx),
            y=float(dy),
            w=float(dw),
            h=float(dh),
            fill_hex=_rgb_to_hex(med),
            corner_radius=round(min(dw, dh) / 2.0, 2),
            parent_layout_mode=str(parent.get("layoutMode", "NONE")),
        )
        children = parent.get("children")
        if isinstance(children, list):
            children.append(dot_frame)
            recovered_ids.append(dot_id)
        if idx_counter >= 6:
            break


def _recover_desktop_modal_scrim(
    orig_arr: np.ndarray,
    rend_arr: np.ndarray,
    root: dict[str, Any],
    dpi_scale: float,
    recovered_ids: list[str],
) -> None:
    """
    On landscape screens (`img_w >= img_h`), detect a uniform dimmed perimeter
    band (luminance 60-190, low variance) framing a centered high-contrast
    modal card (width 30%-70% of canvas), and emit a full-canvas semi-transparent
    scrim FRAME (`#0F172A`, `opacity: 0.5`) beneath the modal card.
    """
    img_h, img_w = orig_arr.shape[:2]
    if img_w < img_h or img_w < 200 or img_h < 150:
        return

    children = root.get("children")
    if not isinstance(children, list):
        return

    # Skip if a full-canvas semi-transparent scrim already exists
    for ch in children:
        if not isinstance(ch, dict) or ch.get("type") != "FRAME":
            continue
        cx1, cy1, cx2, cy2 = _node_box(ch)
        if (
            str(ch.get("id", "")).startswith("res-scrim-")
            or (
                (cx2 - cx1) >= img_w * 0.95
                and (cy2 - cy1) >= img_h * 0.95
                and float(ch.get("opacity", 1.0)) < 0.90
            )
        ):
            return

    # Sample the outer perimeter band (top/bottom/left/right 8% strips)
    band_y = max(8, int(round(img_h * 0.08)))
    band_x = max(8, int(round(img_w * 0.08)))
    perim_px = np.concatenate(
        [
            orig_arr[:band_y, :, :].reshape(-1, 3),
            orig_arr[img_h - band_y :, :, :].reshape(-1, 3),
            orig_arr[band_y : img_h - band_y, :band_x, :].reshape(-1, 3),
            orig_arr[band_y : img_h - band_y, img_w - band_x :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    if perim_px.shape[0] < 100:
        return

    perim_med = np.median(perim_px, axis=0)
    perim_lum = float(
        0.2126 * perim_med[0] + 0.7152 * perim_med[1] + 0.0722 * perim_med[2]
    )
    if not (60.0 <= perim_lum <= 190.0):
        return

    perim_dists = np.linalg.norm(perim_px - perim_med, axis=1)
    if float(np.median(perim_dists)) > 18.0 or float(np.mean(perim_dists <= 22.0)) < 0.55:
        return

    # Detect a centered high-contrast modal card (width 30%-70% of canvas)
    orig_lum = (
        0.2126 * orig_arr[:, :, 0]
        + 0.7152 * orig_arr[:, :, 1]
        + 0.0722 * orig_arr[:, :, 2]
    )
    hc_mask = (
        (np.linalg.norm(orig_arr - perim_med, axis=2) >= 35.0)
        & (np.abs(orig_lum - perim_lum) >= 35.0)
    ).astype(np.uint8) * 255
    # Bridge thin internal dividers (e.g. split 2-column checkout modal)
    close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
    hc_closed = cv2.morphologyEx(hc_mask, cv2.MORPH_CLOSE, close_k)
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(hc_closed)

    modal_box: Optional[tuple[float, float, float, float]] = None
    best_area = 0
    for lbl in range(1, n_lbl):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if not (img_w * 0.30 <= bw <= img_w * 0.70):
            continue
        if bh < img_h * 0.25 or bh > img_h * 0.92:
            continue
        if bx < img_w * 0.08 or (bx + bw) > img_w * 0.92:
            continue
        cx = bx + bw / 2.0
        if abs(cx - img_w / 2.0) > img_w * 0.15:
            continue
        if area < int(bw * bh * 0.50):
            continue
        card_lum = float(np.median(orig_lum[by : by + bh, bx : bx + bw]))
        if abs(card_lum - perim_lum) < 35.0:
            continue
        if area > best_area:
            best_area = area
            modal_box = (float(bx), float(by), float(bx + bw), float(by + bh))

    if modal_box is None:
        return

    scrim_id = "res-scrim-0"
    scrim_frame = _make_frame_node(
        node_id=scrim_id,
        name="Modal Scrim",
        x=0.0,
        y=0.0,
        w=float(img_w),
        h=float(img_h),
        fill_hex="#0F172A",
        corner_radius=0.0,
        parent_layout_mode=str(root.get("layoutMode", "NONE")),
    )
    scrim_frame["opacity"] = 0.5

    # Place scrim directly beneath the modal card (or its enclosing root child)
    mx1, my1, mx2, my2 = modal_box
    mcx, mcy = 0.5 * (mx1 + mx2), 0.5 * (my1 + my2)
    insert_idx: Optional[int] = None
    for idx, ch in enumerate(children):
        if not isinstance(ch, dict) or ch.get("type") != "FRAME":
            continue
        cx1, cy1, cx2, cy2 = _node_box(ch)
        if cx1 <= mcx <= cx2 and cy1 <= mcy <= cy2:
            insert_idx = idx
            break
    if insert_idx is None:
        insert_idx = 0

    # If the root canvas fill was sampled from the already-dimmed perimeter,
    # un-dim it so the emitted 0.5-opacity #0F172A scrim does not double-darken
    # the underlying page surface.
    root_fills = root.get("fills") or []
    if (
        root_fills
        and isinstance(root_fills[0], dict)
        and root_fills[0].get("type") == "SOLID"
    ):
        raw_c = str(root_fills[0].get("color", "")).lstrip("#")
        if len(raw_c) == 6:
            root_rgb = np.array(
                [int(raw_c[0:2], 16), int(raw_c[2:4], 16), int(raw_c[4:6], 16)],
                dtype=np.float32,
            )
            if float(np.linalg.norm(root_rgb - perim_med)) <= 20.0:
                scrim_rgb = np.array([15.0, 23.0, 42.0], dtype=np.float32)
                undimmed = np.clip(2.0 * perim_med - scrim_rgb, 0.0, 255.0)
                root_fills[0]["color"] = _rgb_to_hex(undimmed)

    children.insert(insert_idx, scrim_frame)
    recovered_ids.append(scrim_id)


def _recover_missing_modal_sheet(
    orig_arr: np.ndarray,
    rend_arr: np.ndarray,
    root: dict[str, Any],
    dpi_scale: float,
    recovered_ids: list[str],
) -> None:
    """
    Detect a missing full-width rounded bottom-sheet modal container on portrait
    screens (e.g. Swap's '#131722' bottom sheet sitting over a dimmed '#0B0E14'
    canvas), or delegate to `_recover_desktop_modal_scrim` on landscape screens.
    """
    img_h, img_w = orig_arr.shape[:2]
    if img_w >= img_h:
        _recover_desktop_modal_scrim(orig_arr, rend_arr, root, dpi_scale, recovered_ids)
        return
    if img_h < img_w * 1.2:
        return

    delta = np.linalg.norm(orig_arr - rend_arr, axis=2)
    # Exclude areas already covered by non-root FRAME fills
    covered = np.zeros((img_h, img_w), dtype=bool)
    for node, parent in _walk_with_parents(root):
        if parent is None:
            continue
        if node.get("type") == "FRAME" and node.get("fills"):
            x1, y1, x2, y2 = _node_box(node)
            covered[
                max(0, int(round(y1))) : min(img_h, int(round(y2))),
                max(0, int(round(x1))) : min(img_w, int(round(x2))),
            ] = True

    sheet_mask = (delta >= 7.5) & (delta <= 90.0) & ~covered
    # Scan rows from top (y >= 12% of height) for the start of a full-width modal surface
    y_start_min = int(img_h * 0.12)
    y_start_max = int(img_h * 0.45)
    row_cov = np.mean(sheet_mask, axis=1)
    sheet_top: Optional[int] = None
    for y in range(y_start_min, y_start_max):
        if row_cov[y] >= 0.62:
            # Verify sustained coverage over next 24 rows (not a thin divider)
            if float(np.mean(row_cov[y : min(img_h, y + 24)])) >= 0.45:
                sheet_top = y
                break
    if sheet_top is None:
        return

    # Confirm the sheet surface extends through the lower half of the screen
    lower_band = sheet_mask[sheet_top:, :]
    if float(np.mean(lower_band)) < 0.25:
        return

    sheet_pixels = orig_arr[sheet_top:, :][lower_band]
    if sheet_pixels.size < 200:
        return
    med = np.median(sheet_pixels, axis=0)
    if float(np.median(np.linalg.norm(sheet_pixels - med, axis=1))) > 10.0:
        return

    # If a full-width same-color top drag-handle band sits directly above
    # `sheet_top` (e.g. Swap modal's top strip y=515..614), absorb it into the
    # single unified Modal Sheet from `band.y` so there is zero horizontal seam.
    merged_band: Optional[dict[str, Any]] = None
    for ch in root.get("children") or []:
        if isinstance(ch, dict) and ch.get("type") == "FRAME":
            cx1, cy1, cx2, cy2 = _node_box(ch)
            cw, ch_h = cx2 - cx1, cy2 - cy1
            if cw >= img_w * 0.85 and abs(cy1 - sheet_top) <= 40 and ch_h >= img_h * 0.35:
                return
            if (
                cw >= img_w * 0.85
                and 20.0 <= ch_h <= 180.0 * dpi_scale
                and abs(cy2 - sheet_top) <= 18.0
                and cy1 >= img_h * 0.10
            ):
                fills = ch.get("fills") or []
                if fills and isinstance(fills[0], dict) and fills[0].get("type") == "SOLID":
                    c = str(fills[0].get("color", "")).lstrip("#")
                    if len(c) == 6:
                        brgb = np.array(
                            [int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)],
                            dtype=np.float32,
                        )
                        if float(np.linalg.norm(brgb - med)) <= 14.0:
                            merged_band = ch
                            sheet_top = int(round(cy1))
                            break

    sheet_id = "res-sheet-0"
    rad = round(min(32.0 * dpi_scale, 48.0), 1)
    sheet_frame = _make_frame_node(
        node_id=sheet_id,
        name="Modal Sheet",
        x=0.0,
        y=float(sheet_top),
        w=float(img_w),
        h=float(img_h - sheet_top),
        fill_hex=_rgb_to_hex(med),
        corner_radius=rad,
        parent_layout_mode=str(root.get("layoutMode", "NONE")),
    )
    sheet_frame["cornerRadius"] = {
        "topLeft": rad,
        "topRight": rad,
        "bottomRight": 0.0,
        "bottomLeft": 0.0,
    }
    children = root.get("children")
    if isinstance(children, list):
        if merged_band is not None and merged_band in children:
            # Promote drag-handle children out of the split band before removing it
            band_idx = children.index(merged_band)
            promoted_kids = list(merged_band.get("children") or [])
            children.remove(merged_band)
            for offset, pk in enumerate(promoted_kids):
                children.insert(min(band_idx + offset, len(children)), pk)
        children.insert(0, sheet_frame)
        recovered_ids.append(sheet_id)
        # Update uncovered canvas pixels in rend_arr below sheet_top to the
        # recovered sheet fill so subsequent pill/badge/dot checks compare
        # against the modal sheet surface instead of the old dimmed backdrop.
        root_bg = np.median(rend_arr[: max(8, sheet_top // 2), :].reshape(-1, 3), axis=0)
        bg_uncovered = ~covered[sheet_top:, :] & (
            np.linalg.norm(rend_arr[sheet_top:, :] - root_bg, axis=2) <= 10.0
        )
        rend_arr[sheet_top:, :][bg_uncovered] = med


def recover_missing_residuals(
    original_img: Image.Image,
    rendered_img: Image.Image,
    ir_doc: dict[str, Any],
) -> list[str]:
    """
    Closed-loop residual recovery pass (`Δ = |Original - Rendered|`):
    Inspects the visual difference between the original screenshot and the
    composited IR preview to automatically recover missing subtle pills behind
    text, circular icon containers, tiny indicator/decimal dots, and modal
    bottom sheets. Modifies `ir_doc` in place and returns recovered node IDs.
    """
    root = ir_doc.get("root")
    if not isinstance(root, dict):
        return []

    orig_rgb = original_img.convert("RGB")
    rend_rgb = rendered_img.convert("RGB")
    if rend_rgb.size != orig_rgb.size:
        rend_rgb = rend_rgb.resize(orig_rgb.size, Image.Resampling.BILINEAR)

    orig_arr = np.asarray(orig_rgb, dtype=np.float32)
    rend_arr = np.array(rend_rgb, dtype=np.float32, copy=True)
    img_w, img_h = orig_rgb.size
    dpi_scale = _estimate_dpi_scale(img_w, img_h)

    recovered_ids: list[str] = []
    _recover_missing_modal_sheet(orig_arr, rend_arr, root, dpi_scale, recovered_ids)
    _recover_missing_text_pills(orig_arr, rend_arr, root, dpi_scale, recovered_ids)
    _recover_missing_icon_circles(orig_arr, rend_arr, root, dpi_scale, recovered_ids)
    _recover_missing_dots(orig_arr, rend_arr, root, dpi_scale, recovered_ids)
    return recovered_ids
