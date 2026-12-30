from __future__ import annotations

from statistics import median
from typing import Any, Optional

from pydantic import BaseModel, Field

from layout_solver.auto_layout import solve_layout_tree
from layout_solver.models import (
    SemanticMap,
    SolvedNode,
    VisionExtractionResult,
    normalize_extraction,
)
from layout_solver.vlm_grouper import HeuristicSemanticGrouper


def _is_rtl_arabic_text(text: str) -> bool:
    """
    Return True when at least 40% of alphabetic characters in `text` fall
    within Arabic (U+0600..U+06FF, U+0750..U+077F, U+08A0..U+08FF) or
    Hebrew (U+0590..U+05FF) Unicode blocks.
    """
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return False
    rtl_count = sum(
        1
        for ch in alpha_chars
        if ("\u0590" <= ch <= "\u05FF")
        or ("\u0600" <= ch <= "\u06FF")
        or ("\u0750" <= ch <= "\u077F")
        or ("\u08A0" <= ch <= "\u08FF")
    )
    return (rtl_count / float(len(alpha_chars))) >= 0.40


class CompilationResult(BaseModel):
    document: dict[str, Any]
    auto_layout_coverage: float = Field(ge=0.0, le=100.0)
    multi_child_frames: int = Field(ge=0)
    auto_layout_frames: int = Field(ge=0)


def compute_auto_layout_coverage(document: dict[str, Any]) -> tuple[float, int, int]:
    """
    Calculate the percentage of multi-child FRAME nodes in an IR v1 DesignDocument
    that use HORIZONTAL or VERTICAL Auto Layout.
    Returns (coverage_percent, multi_child_frames, auto_layout_frames).
    """
    multi_child = 0
    auto_layout = 0

    def walk(node: dict[str, Any]) -> None:
        nonlocal multi_child, auto_layout
        if node.get("type") != "FRAME":
            return
        children = node.get("children") or []
        if len(children) >= 2:
            multi_child += 1
            if node.get("layoutMode") in ("HORIZONTAL", "VERTICAL"):
                auto_layout += 1
        for child in children:
            if isinstance(child, dict):
                walk(child)

    root = document.get("root")
    if isinstance(root, dict):
        walk(root)

    if multi_child == 0:
        return 100.0, 0, 0
    coverage = round((auto_layout / multi_child) * 100.0, 2)
    return coverage, multi_child, auto_layout


def _make_plus_icon_node(
    orig: dict[str, Any],
    label_font_size: float,
) -> dict[str, Any]:
    """
    Replace a small standalone '+' OCR TEXT node inside a CTA button (e.g.
    '+ New Rule', '+ Create Project') with a crisp editable SVG plus icon sized
    to match the label's cap height (~0.78 * fontSize).
    """
    ob = orig["bounds"]
    icon_dim = round(max(float(ob["height"]), float(ob["width"]), label_font_size * 0.78), 2)
    cx = float(ob["x"]) + float(ob["width"]) / 2.0
    cy = float(ob["y"]) + float(ob["height"]) / 2.0
    nx = round(cx - icon_dim / 2.0, 2)
    ny = round(cy - icon_dim / 2.0, 2)
    color = str(orig.get("color") or "#FFFFFF")
    sw = round(max(1.5, icon_dim * 0.13), 2)
    pad = round(icon_dim * 0.16, 2)
    mid = round(icon_dim / 2.0, 2)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{icon_dim:g}" height="{icon_dim:g}" '
        f'viewBox="0 0 {icon_dim:g} {icon_dim:g}">'
        f'<line x1="{mid:g}" y1="{pad:g}" x2="{mid:g}" y2="{icon_dim - pad:g}" '
        f'stroke="{color}" stroke-width="{sw:g}" stroke-linecap="round"/>'
        f'<line x1="{pad:g}" y1="{mid:g}" x2="{icon_dim - pad:g}" y2="{mid:g}" '
        f'stroke="{color}" stroke-width="{sw:g}" stroke-linecap="round"/>'
        f"</svg>"
    )
    return {
        "id": orig["id"],
        "name": "plus",
        "type": "VECTOR",
        "bounds": {"x": nx, "y": ny, "width": icon_dim, "height": icon_dim},
        "visible": True,
        "opacity": 1.0,
        "iconLibrary": "lucide",
        "iconName": "plus",
        "color": color,
        "svgPath": svg,
    }


def _harmonize_sibling_card_typography(children: list[dict[str, Any]]) -> None:
    """
    When a container holds 2+ similarly-sized sibling card FRAMEs (e.g.
    Category Budgets cards on Analytics or 4 KPI cards on PulseAI), harmonize
    fontSize, fontWeight, and fontFamily across text nodes sitting at the same
    relative (x, y) role inside each card.
    """
    cards = [
        c
        for c in children
        if c.get("type") == "FRAME"
        and c.get("bounds")
        and float(c["bounds"].get("width", 0)) >= 120.0
        and float(c["bounds"].get("height", 0)) >= 60.0
    ]
    if len(cards) < 2:
        return

    # Group cards with closely matching dimensions (±18%)
    groups: list[list[dict[str, Any]]] = []
    for card in cards:
        cw = float(card["bounds"]["width"])
        ch = float(card["bounds"]["height"])
        placed = False
        for grp in groups:
            rw = float(grp[0]["bounds"]["width"])
            rh = float(grp[0]["bounds"]["height"])
            if abs(cw - rw) / max(rw, 1.0) <= 0.18 and abs(ch - rh) / max(rh, 1.0) <= 0.18:
                grp.append(card)
                placed = True
                break
        if not placed:
            groups.append([card])

    def _collect_rel_texts(
        node: dict[str, Any], card_x: float, card_y: float, card_w: float, card_h: float
    ) -> list[tuple[float, float, dict[str, Any]]]:
        out: list[tuple[float, float, dict[str, Any]]] = []
        for ch in node.get("children") or []:
            if not isinstance(ch, dict):
                continue
            if ch.get("type") == "TEXT" and ch.get("bounds"):
                tb = ch["bounds"]
                rx = (float(tb["x"]) - card_x) / max(card_w, 1.0)
                ry = (float(tb["y"]) - card_y) / max(card_h, 1.0)
                out.append((rx, ry, ch))
            elif ch.get("type") == "FRAME":
                out.extend(_collect_rel_texts(ch, card_x, card_y, card_w, card_h))
        return out

    for grp in groups:
        if len(grp) < 2:
            continue
        card_texts = [
            _collect_rel_texts(
                c,
                float(c["bounds"]["x"]),
                float(c["bounds"]["y"]),
                float(c["bounds"]["width"]),
                float(c["bounds"]["height"]),
            )
            for c in grp
        ]
        # Cluster texts across distinct cards that occupy the same relative slot
        # (within Δrx <= 0.12, Δry <= 0.14)
        used: set[tuple[int, int]] = set()
        for ci, items in enumerate(card_texts):
            for ti, (rx, ry, tnode) in enumerate(items):
                if (ci, ti) in used:
                    continue
                slot = [tnode]
                used.add((ci, ti))
                for cj in range(ci + 1, len(card_texts)):
                    best_j = None
                    best_d = 1e9
                    for tj, (rx2, ry2, t2) in enumerate(card_texts[cj]):
                        if (cj, tj) in used:
                            continue
                        if abs(rx - rx2) <= 0.12 and abs(ry - ry2) <= 0.14:
                            d = abs(rx - rx2) + abs(ry - ry2)
                            if d < best_d:
                                best_d = d
                                best_j = (tj, t2)
                    if best_j is not None:
                        used.add((cj, best_j[0]))
                        slot.append(best_j[1])
                if len(slot) < 2:
                    continue
                sizes = [float(n.get("fontSize", 14.0)) for n in slot]
                if min(sizes) > 0 and (max(sizes) / min(sizes)) <= 1.65:
                    snapped_fs = round(float(median(sizes)) * 2.0) / 2.0
                    for n in slot:
                        n["fontSize"] = snapped_fs
                weights = [int(n.get("fontWeight") or 400) for n in slot]
                target_w = max(400, min(700, int(round(float(median(weights)) / 100.0) * 100)))
                fams = [str(n.get("fontFamily", "Inter")) for n in slot]
                target_fam = max(set(fams), key=fams.count)
                for n in slot:
                    n["fontWeight"] = target_w
                    n["fontFamily"] = target_fam


def _normalize_sibling_row_font_sizes(
    children: list[dict[str, Any]],
    parent_bounds: Optional[dict[str, Any]] = None,
) -> None:
    """
    Snap horizontally aligned sibling TEXT labels (table headers, tab-bar
    labels, action labels, numpad rows, AND 2-item button '+ Label' pairs) to
    a consistent median fontSize & fontWeight, convert standalone button '+'
    glyphs into crisp sized SVG plus vectors, harmonize vertically stacked
    sibling columns, and harmonize sibling cards' typography.
    """
    _harmonize_sibling_card_typography(children)

    text_nodes = [c for c in children if c.get("type") == "TEXT" and c.get("bounds")]
    if len(text_nodes) < 2:
        return

    # 1. Compact button 2-item symbol + label sync (e.g. "+" + "New Rule" / "Create Project")
    if len(text_nodes) == 2 and parent_bounds is not None:
        pw = float(parent_bounds.get("width", 0.0))
        ph = float(parent_bounds.get("height", 0.0))
        if pw <= 520.0 and ph <= 150.0:
            a, b = text_nodes[0], text_nodes[1]
            ac = str(a.get("characters", "")).strip()
            bc = str(b.get("characters", "")).strip()
            cy_a = float(a["bounds"]["y"]) + float(a["bounds"]["height"]) / 2.0
            cy_b = float(b["bounds"]["y"]) + float(b["bounds"]["height"]) / 2.0
            if abs(cy_a - cy_b) <= max(float(a["bounds"]["height"]), float(b["bounds"]["height"])) * 0.75:
                if ac == "+" and len(bc) >= 2:
                    idx_a = children.index(a)
                    children[idx_a] = _make_plus_icon_node(a, float(b.get("fontSize", 14.0)))
                    return
                if bc == "+" and len(ac) >= 2:
                    idx_b = children.index(b)
                    children[idx_b] = _make_plus_icon_node(b, float(a.get("fontSize", 14.0)))
                    return
                if len(ac) == 1 and ac in ("-", "×", "→", "←") and len(bc) >= 2:
                    a["fontSize"] = b.get("fontSize", a.get("fontSize", 14.0))
                    a["fontWeight"] = b.get("fontWeight", a.get("fontWeight", 600))
                elif len(bc) == 1 and bc in ("-", "×", "→", "←") and len(ac) >= 2:
                    b["fontSize"] = a.get("fontSize", b.get("fontSize", 14.0))
                    b["fontWeight"] = a.get("fontWeight", b.get("fontWeight", 600))

    # 2. Horizontally aligned sibling rows (3+ items)
    if len(text_nodes) >= 3:
        rows: list[list[dict[str, Any]]] = []
        for node in sorted(text_nodes, key=lambda n: float(n["bounds"]["y"])):
            b = node["bounds"]
            cy = float(b["y"]) + float(b["height"]) / 2.0
            bh = max(1.0, float(b["height"]))
            placed = False
            for row in rows:
                ref_b = row[0]["bounds"]
                ref_cy = float(ref_b["y"]) + float(ref_b["height"]) / 2.0
                ref_h = max(1.0, float(ref_b["height"]))
                if abs(cy - ref_cy) <= max(bh, ref_h) * 0.55:
                    row.append(node)
                    placed = True
                    break
            if not placed:
                rows.append([node])

        for row in rows:
            if len(row) < 3:
                continue
            sizes = [float(n.get("fontSize", 14.0)) for n in row]
            min_s, max_s = min(sizes), max(sizes)
            all_short_keys = all(
                len(str(n.get("characters", "")).strip()) <= 2 for n in row
            )
            max_ratio = 1.9 if all_short_keys else 1.5
            if min_s > 0 and (max_s / min_s) <= max_ratio:
                snapped = round(float(median(sizes)) * 2.0) / 2.0
                weights = [int(n.get("fontWeight") or 400) for n in row]
                target_w = max(400, min(700, int(round(float(median(weights)) / 100.0) * 100)))
                cys = [float(n["bounds"]["y"]) + float(n["bounds"]["height"]) / 2.0 for n in row]
                med_cy = float(median(cys))
                for n in row:
                    n["fontSize"] = snapped
                    n["fontWeight"] = target_w
                    nb = n["bounds"]
                    cur_cy = float(nb["y"]) + float(nb["height"]) / 2.0
                    if abs(cur_cy - med_cy) <= max(8.0, float(nb["height"]) * 0.35):
                        nb["y"] = round(med_cy - float(nb["height"]) / 2.0, 2)

    # 3. Vertically stacked sibling columns (3+ items sharing left OR right edge,
    #    e.g. legend labels Housing/Food/Travel/Software or right-aligned $1,798/$1,027/$813/$642).
    if len(text_nodes) >= 3:
        for edge_mode in ("left", "right"):
            cols: list[list[dict[str, Any]]] = []
            for node in sorted(text_nodes, key=lambda n: float(n["bounds"]["x"])):
                nb = node["bounds"]
                edge_val = (
                    float(nb["x"])
                    if edge_mode == "left"
                    else float(nb["x"]) + float(nb["width"])
                )
                placed = False
                for col in cols:
                    rb = col[0]["bounds"]
                    ref_val = (
                        float(rb["x"])
                        if edge_mode == "left"
                        else float(rb["x"]) + float(rb["width"])
                    )
                    if abs(edge_val - ref_val) <= 18.0:
                        col.append(node)
                        placed = True
                        break
                if not placed:
                    cols.append([node])

            for col in cols:
                if len(col) < 3:
                    continue
                col_sorted = sorted(col, key=lambda n: float(n["bounds"]["y"]))
                if any(
                    float(col_sorted[i + 1]["bounds"]["y"])
                    < float(col_sorted[i]["bounds"]["y"]) + float(col_sorted[i]["bounds"]["height"]) * 0.5
                    for i in range(len(col_sorted) - 1)
                ):
                    continue
                sizes = [float(n.get("fontSize", 14.0)) for n in col_sorted]
                min_s, max_s = min(sizes), max(sizes)
                if min_s > 0 and (max_s / min_s) <= 1.55:
                    snapped = round(float(median(sizes)) * 2.0) / 2.0
                    weights = [int(n.get("fontWeight") or 400) for n in col_sorted]
                    target_w = max(400, min(700, int(round(float(median(weights)) / 100.0) * 100)))
                    for n in col_sorted:
                        n["fontSize"] = snapped
                        n["fontWeight"] = target_w
                # Harmonize right-aligned numeric/currency column fontFamily
                if edge_mode == "right" and all(
                    any(ch.isdigit() for ch in str(n.get("characters", "")))
                    for n in col_sorted
                ):
                    fams = [str(n.get("fontFamily", "Inter")) for n in col_sorted]
                    if "JetBrains Mono" in fams and fams.count("JetBrains Mono") >= len(fams) / 2:
                        target_fam = "JetBrains Mono"
                    else:
                        target_fam = max(set(fams), key=fams.count)
                    for n in col_sorted:
                        n["fontFamily"] = target_fam


class IRCompiler:
    """
    Compiles a VisionExtractionResult + SemanticMap into a valid IR v1
    DesignDocument dictionary matching `packages/ir-schema` and
    `apps/api-gateway/app/models/ir.py`.
    """

    def __init__(self) -> None:
        self._default_grouper = HeuristicSemanticGrouper()
        self.last_auto_layout_coverage: float = 0.0

    def compile(
        self,
        extraction: Any,
        semantics: Optional[SemanticMap] = None,
    ) -> dict[str, Any]:
        result = self.compile_with_metrics(extraction, semantics)
        return result.document

    def compile_with_metrics(
        self,
        extraction: Any,
        semantics: Optional[SemanticMap] = None,
    ) -> CompilationResult:
        ext: VisionExtractionResult = normalize_extraction(extraction)
        sem = semantics or self._default_grouper.group(ext)
        solved_root = solve_layout_tree(ext)

        assets: dict[str, dict[str, Any]] = {}
        min_font_size = round(max(7.0, 10.0 * min(1.0, float(ext.ui_scale))), 2)

        def compile_node(node: SolvedNode, is_root: bool = False) -> dict[str, Any]:
            ann = sem.get(node.id)
            default_name = (
                "Root Canvas"
                if is_root
                else (
                    "Column Group"
                    if (node.synthetic and "-col-" in node.id)
                    else (
                        "Row Group"
                        if node.synthetic
                        else (ann.name if ann else node.id)
                    )
                )
            )
            name = ann.name if ann else default_name
            bounds = {
                "x": round(node.bounds.x, 2),
                "y": round(node.bounds.y, 2),
                "width": round(max(0.0, node.bounds.width), 2),
                "height": round(max(0.0, node.bounds.height), 2),
            }

            if node.kind == "TEXT":
                el = node.element
                characters = el.text if el and el.text is not None else ""
                stripped = characters.strip()
                raw_box = el.bounds if el is not None else node.bounds
                if el and el.font_size_hint is not None:
                    hint_fs = float(el.font_size_hint)
                    if (
                        "\n" not in characters
                        and len(stripped) >= 4
                        and raw_box.width > 0
                    ):
                        is_mono_hint = bool(
                            el.font_family_hint and "mono" in el.font_family_hint.lower()
                        )
                        char_advance = 0.58 if is_mono_hint else 0.50
                        width_cap = (
                            raw_box.width / max(len(stripped) * char_advance, 1.0)
                        ) * 1.08
                        hint_fs = min(hint_fs, width_cap)
                    font_size = round(max(min_font_size, min(140.0, hint_fs)), 2)
                else:
                    has_descenders = any(ch in stripped for ch in "gjpqy")
                    digit_or_upper = sum(
                        1 for ch in stripped if ch.isdigit() or ch.isupper()
                    )
                    is_cap_numeric = (
                        len(stripped) >= 1
                        and not has_descenders
                        and (digit_or_upper / max(len(stripped), 1)) >= 0.45
                    )
                    height_factor = 0.88 if (len(stripped) == 1 and is_cap_numeric) else (0.84 if is_cap_numeric else 0.72)
                    height_based = raw_box.height * height_factor
                    if (
                        "\n" not in characters
                        and len(stripped) >= 3
                        and raw_box.width > 0
                    ):
                        is_mono_hint = bool(
                            el and el.font_family_hint and "mono" in el.font_family_hint.lower()
                        )
                        char_advance = 0.58 if is_mono_hint else 0.52
                        width_cap = raw_box.width / max(len(stripped) * char_advance, 1.0)
                        raw_font_size = min(height_based, width_cap)
                    else:
                        raw_font_size = height_based
                    font_size = round(max(min_font_size, min(140.0, raw_font_size)), 2)
                is_single_line = (
                    "\n" not in characters
                    and node.bounds.height <= font_size * 2.2
                )
                text_auto_resize = "WIDTH_AND_HEIGHT" if is_single_line else "HEIGHT"
                if el and el.font_weight_hint is not None:
                    font_weight = el.font_weight_hint
                else:
                    font_weight = (
                        700 if font_size >= 24 else (600 if font_size >= 18 else 400)
                    )
                color = (
                    el.colors.foreground_hex
                    if el and el.colors
                    else "#0F172A"
                )
                font_family = (
                    el.font_family_hint
                    if el and el.font_family_hint
                    else "Inter"
                )
                text_dict: dict[str, Any] = {
                    "id": node.id,
                    "name": name,
                    "type": "TEXT",
                    "bounds": bounds,
                    "visible": True,
                    "opacity": 1.0,
                    "characters": characters,
                    "fontFamily": font_family,
                    "fontWeight": font_weight,
                    "fontSize": font_size,
                    "lineHeight": {"unit": "AUTO"},
                    "textAutoResize": text_auto_resize,
                    "color": color,
                }
                if _is_rtl_arabic_text(characters):
                    text_dict["textAlignHorizontal"] = "RIGHT"
                elif el and el.text_align_hint:
                    text_dict["textAlignHorizontal"] = el.text_align_hint
                if el and el.text_decoration_hint in ("STRIKETHROUGH", "UNDERLINE"):
                    text_dict["textDecoration"] = el.text_decoration_hint
                if el and el.styled_runs:
                    text_dict["styledRanges"] = [
                        {
                            "start": run.start,
                            "end": run.end,
                            **({"color": run.color} if run.color else {}),
                            **(
                                {"fontWeight": run.font_weight}
                                if run.font_weight is not None
                                else {}
                            ),
                        }
                        for run in el.styled_runs
                    ]
                return text_dict

            if node.kind == "IMAGE":
                asset_id = f"asset-{node.id}"
                assets[asset_id] = {
                    "id": asset_id,
                    "type": "IMAGE",
                    "uri": f"screenshot://crop/{node.id}",
                    "mimeType": "image/png",
                    "width": max(1.0, bounds["width"]),
                    "height": max(1.0, bounds["height"]),
                }
                image_dict: dict[str, Any] = {
                    "id": node.id,
                    "name": name,
                    "type": "IMAGE",
                    "bounds": bounds,
                    "visible": True,
                    "opacity": 1.0,
                    "assetId": asset_id,
                    "cropBox": bounds,
                    "scaleMode": "CROP",
                }
                if (
                    node.element
                    and node.element.corner_radius is not None
                    and node.element.corner_radius > 0
                ):
                    image_dict["cornerRadius"] = round(
                        float(node.element.corner_radius), 2
                    )
                return image_dict

            if node.kind == "VECTOR":
                el = node.element
                matched_icon_name = (el.icon_name if el else None) or (
                    ann.icon_name if ann else None
                )
                matched_icon_library = (
                    (ann.icon_library if ann else None)
                    if matched_icon_name
                    else None
                )
                if el and el.svg_path and el.colors:
                    color = el.colors.foreground_hex
                elif el and el.colors:
                    color = el.colors.background_hex
                else:
                    color = "#0F172A"
                vector_dict: dict[str, Any] = {
                    "id": node.id,
                    "name": name,
                    "type": "VECTOR",
                    "bounds": bounds,
                    "visible": True,
                    "opacity": 1.0,
                    "color": color,
                }
                if matched_icon_name:
                    vector_dict["iconLibrary"] = matched_icon_library or "lucide"
                    vector_dict["iconName"] = matched_icon_name
                if el and el.svg_path:
                    vector_dict["svgPath"] = el.svg_path
                elif not matched_icon_name:
                    w_val = max(1.0, float(bounds["width"]))
                    h_val = max(1.0, float(bounds["height"]))
                    vector_dict["svgPath"] = (
                        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_val:g}" '
                        f'height="{h_val:g}" viewBox="0 0 {w_val:g} {h_val:g}">'
                        f'<rect x="1" y="1" width="{max(1.0, w_val - 2):g}" '
                        f'height="{max(1.0, h_val - 2):g}" rx="2" fill="none" '
                        f'stroke="{color}" stroke-width="1.5"/></svg>'
                    )
                return vector_dict

            # FRAME
            layout = node.auto_layout
            fills: list[dict[str, Any]] = []
            bg_hex: Optional[str] = None
            if is_root:
                bg_hex = ext.canvas_background_hex
                fills.append({"type": "SOLID", "color": bg_hex})
            elif node.element and node.element.colors:
                bg_hex = node.element.colors.background_hex
                grad = node.element.colors.gradient
                if grad is not None and len(grad.stops) >= 2:
                    fills.append(
                        {
                            "type": "GRADIENT_LINEAR",
                            "angle": grad.angle,
                            "stops": [
                                {"position": s.position, "color": s.color}
                                for s in grad.stops
                            ],
                        }
                    )
                else:
                    fills.append({"type": "SOLID", "color": bg_hex})

            compiled_children = [compile_node(child) for child in node.children]
            _normalize_sibling_row_font_sizes(compiled_children, parent_bounds=bounds)

            frame_dict: dict[str, Any] = {
                "id": node.id,
                "name": name,
                "type": "FRAME",
                "bounds": bounds,
                "visible": True,
                "opacity": 1.0,
                "layoutMode": layout.layout_mode if layout else "NONE",
                "fills": fills,
                "children": compiled_children,
            }

            if not is_root and node.element:
                stroke_hex = node.element.stroke_hex or (
                    node.element.colors.stroke_hex if node.element.colors else None
                )
                if stroke_hex and (bg_hex is None or stroke_hex.upper() != bg_hex.upper()):
                    frame_dict["strokes"] = [
                        {"color": stroke_hex, "weight": 1, "align": "INSIDE"}
                    ]
                if (
                    node.element.corner_radius is not None
                    and node.element.corner_radius > 0
                ):
                    frame_dict["cornerRadius"] = round(
                        float(node.element.corner_radius), 2
                    )
                    # Clip top-bleed illustration/photo banners to the rounded card corners
                    if any(
                        ch.get("type") == "IMAGE"
                        and abs(float(ch["bounds"]["y"]) - float(bounds["y"])) <= 4.5
                        and float(ch["bounds"]["width"]) >= float(bounds["width"]) * 0.90
                        for ch in compiled_children
                    ):
                        frame_dict["clipsContent"] = True
                if node.element.colors and node.element.colors.drop_shadow is not None:
                    ds = node.element.colors.drop_shadow
                    hc = ds.color.lstrip("#")
                    sr, sg, sb = int(hc[0:2], 16), int(hc[2:4], 16), int(hc[4:6], 16)
                    frame_dict["effects"] = [
                        {
                            "type": "DROP_SHADOW",
                            "color": f"rgba({sr}, {sg}, {sb}, {ds.opacity})",
                            "offset": {"x": ds.offset_x, "y": ds.offset_y},
                            "radius": ds.radius,
                        }
                    ]

            if layout and layout.layout_mode != "NONE":
                frame_dict["primaryAxisAlignItems"] = (
                    layout.primary_axis_align_items
                )
                frame_dict["counterAxisAlignItems"] = (
                    layout.counter_axis_align_items
                )
                frame_dict["itemSpacing"] = layout.item_spacing
                frame_dict["padding"] = layout.padding.model_dump()

            return frame_dict

        document: dict[str, Any] = {
            "version": "1.0",
            "canvas": {
                "width": float(ext.image_width),
                "height": float(ext.image_height),
                "backgroundColor": ext.canvas_background_hex,
            },
            "assets": assets,
            "root": compile_node(solved_root, is_root=True),
        }

        coverage, multi_child, auto_frames = compute_auto_layout_coverage(document)
        self.last_auto_layout_coverage = coverage

        return CompilationResult(
            document=document,
            auto_layout_coverage=coverage,
            multi_child_frames=multi_child,
            auto_layout_frames=auto_frames,
        )
