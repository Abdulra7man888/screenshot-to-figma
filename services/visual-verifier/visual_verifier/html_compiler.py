from __future__ import annotations

from html import escape
from typing import Any

_JUSTIFY_MAP = {
    "MIN": "flex-start",
    "CENTER": "center",
    "MAX": "flex-end",
    "SPACE_BETWEEN": "space-between",
}

_ALIGN_MAP = {
    "MIN": "flex-start",
    "CENTER": "center",
    "MAX": "flex-end",
    "BASELINE": "baseline",
}


def _format_color(color: Any) -> str:
    if isinstance(color, str):
        return color
    if isinstance(color, dict):
        r = int(round(float(color.get("r", 0)) * 255))
        g = int(round(float(color.get("g", 0)) * 255))
        b = int(round(float(color.get("b", 0)) * 255))
        a = float(color.get("a", 1.0))
        return f"rgba({r}, {g}, {b}, {a:.3f})"
    return "transparent"


def _extract_background_css(fills: list[dict[str, Any]] | None) -> str | None:
    if not fills:
        return None
    for fill in fills:
        if fill.get("visible") is False:
            continue
        ftype = fill.get("type")
        if ftype == "SOLID":
            return _format_color(fill.get("color"))
        if ftype == "GRADIENT_LINEAR":
            angle = fill.get("angle", 180)
            stops = fill.get("stops", [])
            if len(stops) >= 2:
                stop_str = ", ".join(
                    f"{_format_color(s.get('color'))} {round(float(s.get('position', 0)) * 100)}%"
                    for s in stops
                )
                return f"linear-gradient({angle}deg, {stop_str})"
    return None


def _corner_radius_css(radius: Any) -> str | None:
    if radius is None:
        return None
    if isinstance(radius, (int, float)):
        return f"{radius}px"
    if isinstance(radius, dict):
        tl = radius.get("topLeft", 0)
        tr = radius.get("topRight", 0)
        br = radius.get("bottomRight", 0)
        bl = radius.get("bottomLeft", 0)
        return f"{tl}px {tr}px {br}px {bl}px"
    return None


def _line_height_css(line_height: Any) -> str | None:
    if line_height is None:
        return None
    if isinstance(line_height, (int, float)):
        return f"{line_height}px"
    if isinstance(line_height, dict):
        unit = line_height.get("unit")
        if unit == "AUTO":
            return "normal"
        val = line_height.get("value")
        if val is not None:
            return f"{val}px" if unit == "PIXELS" else f"{val}%"
    return None


def _render_node_html(node: dict[str, Any], parent_layout: str = "NONE") -> str:
    node_id = escape(str(node.get("id", "")))
    node_type = node.get("type", "FRAME")
    bounds = node.get("bounds") or {}
    x = float(bounds.get("x", 0))
    y = float(bounds.get("y", 0))
    w = float(bounds.get("width", 0))
    h = float(bounds.get("height", 0))

    styles: list[str] = ["box-sizing: border-box"]
    if node.get("visible") is False:
        styles.append("display: none")
    if node.get("opacity") is not None and float(node["opacity"]) < 1.0:
        styles.append(f"opacity: {node['opacity']}")

    if parent_layout == "NONE":
        styles.append(f"position: absolute; left: {x}px; top: {y}px")

    if w > 0:
        styles.append(f"width: {w}px")
    if h > 0:
        styles.append(f"height: {h}px")

    radius_css = _corner_radius_css(node.get("cornerRadius"))
    if radius_css:
        styles.append(f"border-radius: {radius_css}")

    strokes = node.get("strokes") or []
    if strokes:
        s0 = strokes[0]
        styles.append(
            f"border: {s0.get('weight', 1)}px solid {_format_color(s0.get('color'))}"
        )

    effects = node.get("effects") or []
    shadows = [
        f"{e.get('offset', {}).get('x', 0)}px {e.get('offset', {}).get('y', 0)}px "
        f"{e.get('radius', 0)}px {e.get('spread', 0)}px {_format_color(e.get('color'))}"
        for e in effects
        if e.get("type") == "DROP_SHADOW" and e.get("visible") is not False
    ]
    if shadows:
        styles.append(f"box-shadow: {', '.join(shadows)}")

    if node_type == "FRAME":
        layout_mode = node.get("layoutMode", "NONE")
        bg = _extract_background_css(node.get("fills"))
        if bg:
            styles.append(f"background: {bg}")

        if layout_mode in ("HORIZONTAL", "VERTICAL"):
            direction = "row" if layout_mode == "HORIZONTAL" else "column"
            styles.append("display: flex")
            styles.append(f"flex-direction: {direction}")
            justify = _JUSTIFY_MAP.get(
                node.get("primaryAxisAlignItems", "MIN"), "flex-start"
            )
            align = _ALIGN_MAP.get(
                node.get("counterAxisAlignItems", "MIN"), "flex-start"
            )
            styles.append(f"justify-content: {justify}")
            styles.append(f"align-items: {align}")
            if node.get("itemSpacing") is not None:
                styles.append(f"gap: {node['itemSpacing']}px")
            pad = node.get("padding")
            if isinstance(pad, dict):
                styles.append(
                    f"padding: {pad.get('top', 0)}px {pad.get('right', 0)}px "
                    f"{pad.get('bottom', 0)}px {pad.get('left', 0)}px"
                )
        else:
            styles.append("position: relative")

        children_html = "".join(
            _render_node_html(child, parent_layout=layout_mode)
            for child in (node.get("children") or [])
        )
        return f'<div data-node-id="{node_id}" data-node-type="FRAME" style="{"; ".join(styles)}">{children_html}</div>'

    if node_type == "TEXT":
        font_family = escape(str(node.get("fontFamily", "Inter")))
        font_size = node.get("fontSize", 14)
        styles.append(f"font-family: '{font_family}', sans-serif")
        styles.append(f"font-size: {font_size}px")
        if node.get("fontWeight"):
            styles.append(f"font-weight: {node['fontWeight']}")
        lh = _line_height_css(node.get("lineHeight"))
        if lh:
            styles.append(f"line-height: {lh}")

        fill_color = _extract_background_css(node.get("fills"))
        text_color = fill_color or (
            _format_color(node["color"]) if node.get("color") else "#0F172A"
        )
        styles.append(f"color: {text_color}")

        chars = escape(str(node.get("characters", "")))
        return f'<span data-node-id="{node_id}" data-node-type="TEXT" style="{"; ".join(styles)}">{chars}</span>'

    if node_type == "IMAGE":
        styles.append("background: #E2E8F0")
        asset_id = escape(str(node.get("assetId", "")))
        return f'<div data-node-id="{node_id}" data-node-type="IMAGE" data-asset-id="{asset_id}" style="{"; ".join(styles)}"></div>'

    # VECTOR
    icon_lib = escape(str(node.get("iconLibrary", "")))
    icon_name = escape(str(node.get("iconName", "")))
    color = _format_color(node.get("color")) if node.get("color") else "#0F172A"
    svg_path = node.get("svgPath")
    if svg_path:
        inner = (
            svg_path
            if str(svg_path).strip().lower().startswith("<svg")
            else f'<svg viewBox="0 0 {max(1, int(w))} {max(1, int(h))}" width="100%" height="100%"><path d="{escape(str(svg_path))}" fill="{color}" /></svg>'
        )
    else:
        inner = f'<svg viewBox="0 0 24 24" width="100%" height="100%"><rect x="3" y="3" width="18" height="18" rx="4" fill="none" stroke="{color}" stroke-width="2" /></svg>'
    return f'<div data-node-id="{node_id}" data-node-type="VECTOR" data-icon="{icon_lib}:{icon_name}" style="{"; ".join(styles)}">{inner}</div>'


def compile_ir_to_html(ir_doc: dict[str, Any]) -> str:
    """Compile an IR v1 DesignDocument dict into standalone HTML + CSS."""
    canvas = ir_doc.get("canvas") or {}
    width = float(canvas.get("width", 800))
    height = float(canvas.get("height", 600))
    bg = _format_color(canvas.get("backgroundColor", "#FFFFFF"))

    root = ir_doc.get("root") or {}
    root_html = _render_node_html(root, parent_layout="FLEX_ROOT")

    return (
        "<!DOCTYPE html>"
        '<html lang="en">'
        "<head>"
        '<meta charset="UTF-8" />'
        "<style>"
        f"html, body {{ margin: 0; padding: 0; width: {width}px; height: {height}px; "
        f"background: {bg}; overflow: hidden; }}"
        "</style>"
        "</head>"
        f"<body>{root_html}</body>"
        "</html>"
    )
