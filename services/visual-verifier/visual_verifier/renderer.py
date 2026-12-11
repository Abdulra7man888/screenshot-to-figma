from __future__ import annotations

from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any

from PIL import Image, ImageDraw

from visual_verifier.html_compiler import compile_ir_to_html


class PreviewRenderer(ABC):
    @abstractmethod
    def render(self, ir_doc: dict[str, Any]) -> Image.Image:
        """Render an IR v1 DesignDocument dict into a PIL RGB Image."""


def _parse_color_to_rgb(color: Any, fallback: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    if isinstance(color, str):
        s = color.strip()
        if s.startswith("#"):
            raw = s[1:]
            if len(raw) in (3, 4):
                return (
                    int(raw[0] * 2, 16),
                    int(raw[1] * 2, 16),
                    int(raw[2] * 2, 16),
                )
            if len(raw) in (6, 8):
                return (
                    int(raw[0:2], 16),
                    int(raw[2:4], 16),
                    int(raw[4:6], 16),
                )
    if isinstance(color, dict):
        return (
            max(0, min(255, int(round(float(color.get("r", 1.0)) * 255)))),
            max(0, min(255, int(round(float(color.get("g", 1.0)) * 255)))),
            max(0, min(255, int(round(float(color.get("b", 1.0)) * 255)))),
        )
    return fallback


def _extract_solid_fill_rgb(node: dict[str, Any]) -> tuple[int, int, int] | None:
    fills = node.get("fills") or []
    for fill in fills:
        if fill.get("visible") is False:
            continue
        if fill.get("type") == "SOLID":
            return _parse_color_to_rgb(fill.get("color"))
    return None


class PillowPreviewRenderer(PreviewRenderer):
    """
    Fast deterministic CPU renderer using Pillow. Draws frames, fills, strokes,
    vectors, image placeholders, and text directly onto a canvas in milliseconds.
    """

    def render(self, ir_doc: dict[str, Any]) -> Image.Image:
        canvas = ir_doc.get("canvas") or {}
        width = max(1, int(round(float(canvas.get("width", 800)))))
        height = max(1, int(round(float(canvas.get("height", 600)))))
        bg = _parse_color_to_rgb(canvas.get("backgroundColor", "#FFFFFF"))

        img = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(img)

        def draw_node(node: dict[str, Any]) -> None:
            if node.get("visible") is False:
                return
            bounds = node.get("bounds") or {}
            x1 = int(round(float(bounds.get("x", 0))))
            y1 = int(round(float(bounds.get("y", 0))))
            w = max(0, int(round(float(bounds.get("width", 0)))))
            h = max(0, int(round(float(bounds.get("height", 0)))))
            x2 = x1 + w
            y2 = y1 + h
            ntype = node.get("type", "FRAME")

            if ntype == "FRAME":
                fill_rgb = _extract_solid_fill_rgb(node)
                strokes = node.get("strokes") or []
                outline_rgb = (
                    _parse_color_to_rgb(strokes[0].get("color"))
                    if strokes
                    else None
                )
                stroke_w = int(round(float(strokes[0].get("weight", 1)))) if strokes else 0

                if (fill_rgb is not None or outline_rgb is not None) and w > 0 and h > 0:
                    radius = node.get("cornerRadius")
                    if isinstance(radius, (int, float)) and radius > 0:
                        draw.rounded_rectangle(
                            [x1, y1, x2, y2],
                            radius=int(round(radius)),
                            fill=fill_rgb,
                            outline=outline_rgb,
                            width=max(1, stroke_w) if outline_rgb else 0,
                        )
                    else:
                        draw.rectangle(
                            [x1, y1, x2, y2],
                            fill=fill_rgb,
                            outline=outline_rgb,
                            width=max(1, stroke_w) if outline_rgb else 0,
                        )

                for child in node.get("children") or []:
                    if isinstance(child, dict):
                        draw_node(child)

            elif ntype == "IMAGE":
                if w > 0 and h > 0:
                    fill_rgb = _extract_solid_fill_rgb(node) or (203, 213, 225)
                    draw.rectangle([x1, y1, x2, y2], fill=fill_rgb)

            elif ntype == "VECTOR":
                if w > 0 and h > 0:
                    color = _parse_color_to_rgb(
                        node.get("color"), fallback=(15, 23, 42)
                    )
                    draw.rectangle([x1, y1, x2, y2], fill=color)

            elif ntype == "TEXT":
                text_rgb = _extract_solid_fill_rgb(node) or _parse_color_to_rgb(
                    node.get("color"), fallback=(15, 23, 42)
                )
                chars = str(node.get("characters", ""))
                if chars:
                    draw.text((x1, y1), chars, fill=text_rgb)

        root = ir_doc.get("root")
        if isinstance(root, dict):
            draw_node(root)

        return img


class PlaywrightPreviewRenderer(PreviewRenderer):
    """
    Headless Chromium renderer using Playwright (lazy-imported so CI and
    CPU-only environments do not require browser binaries).
    """

    def render(self, ir_doc: dict[str, Any]) -> Image.Image:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]

        canvas = ir_doc.get("canvas") or {}
        width = max(1, int(round(float(canvas.get("width", 800)))))
        height = max(1, int(round(float(canvas.get("height", 600)))))
        html = compile_ir_to_html(ir_doc)

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": width, "height": height})
                page.set_content(html, wait_until="load")
                png_bytes = page.screenshot(type="png")
            finally:
                browser.close()

        return Image.open(BytesIO(png_bytes)).convert("RGB")
