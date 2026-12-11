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
                font_size = round(max(10.0, min(72.0, node.bounds.height * 0.75)), 2)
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
                    "characters": (el.text if el and el.text is not None else ""),
                    "fontFamily": "Inter",
                    "fontWeight": 600 if font_size >= 18 else 400,
                    "fontSize": font_size,
                    "lineHeight": {"unit": "AUTO"},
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
                return {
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

            if node.kind == "VECTOR":
                el = node.element
                icon_library = (ann.icon_library if ann else None) or "lucide"
                icon_name = (ann.icon_name if ann else None) or "circle"
                color = (
                    el.colors.background_hex
                    if el and el.colors
                    else "#0F172A"
                )
                return {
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

            # FRAME
            layout = node.auto_layout
            fills: list[dict[str, Any]] = []
            if is_root:
                fills.append({"type": "SOLID", "color": ext.canvas_background_hex})
            elif node.element and node.element.colors:
                fills.append(
                    {"type": "SOLID", "color": node.element.colors.background_hex}
                )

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
