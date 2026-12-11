from __future__ import annotations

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

        def compile_node(node: SolvedNode, is_root: bool = False) -> dict[str, Any]:
            ann = sem.get(node.id)
            default_name = (
                "Root Canvas"
                if is_root
                else (
                    "Row Group"
                    if node.synthetic
                    else (ann.name if ann else node.id)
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
                height_based = node.bounds.height * 0.70
                stripped = characters.strip()
                if (
                    "\n" not in characters
                    and len(stripped) >= 3
                    and node.bounds.width > 0
                ):
                    width_cap = node.bounds.width / max(len(stripped) * 0.52, 1.0)
                    raw_font_size = min(height_based, width_cap)
                else:
                    raw_font_size = height_based
                font_size = round(max(10.0, min(72.0, raw_font_size)), 2)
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
                return {
                    "id": node.id,
                    "name": name,
                    "type": "TEXT",
                    "bounds": bounds,
                    "visible": True,
                    "opacity": 1.0,
                    "characters": characters,
                    "fontFamily": "Inter",
                    "fontWeight": font_weight,
                    "fontSize": font_size,
                    "lineHeight": {"unit": "AUTO"},
                    "textAutoResize": text_auto_resize,
                    "color": color,
                }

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
                icon_library = (ann.icon_library if ann else None) or "lucide"
                icon_name = (ann.icon_name if ann else None) or "circle"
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
                    "iconLibrary": icon_library,
                    "iconName": icon_name,
                    "color": color,
                }
                if el and el.svg_path:
                    vector_dict["svgPath"] = el.svg_path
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
                fills.append({"type": "SOLID", "color": bg_hex})

            frame_dict: dict[str, Any] = {
                "id": node.id,
                "name": name,
                "type": "FRAME",
                "bounds": bounds,
                "visible": True,
                "opacity": 1.0,
                "layoutMode": layout.layout_mode if layout else "NONE",
                "fills": fills,
                "children": [compile_node(child) for child in node.children],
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
