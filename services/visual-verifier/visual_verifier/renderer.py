from __future__ import annotations

import math
import os
import re
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from functools import lru_cache
from io import BytesIO
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from visual_verifier.html_compiler import compile_ir_to_html


class PreviewRenderer(ABC):
    @abstractmethod
    def render(
        self,
        ir_doc: dict[str, Any],
        original_image: Optional[Image.Image] = None,
    ) -> Image.Image:
        """Render an IR v1 DesignDocument dict into a PIL RGB Image."""


def _parse_color_to_rgba(
    color: Any,
    fallback: tuple[int, int, int, int] = (255, 255, 255, 255),
    opacity: Optional[float] = None,
) -> tuple[int, int, int, int]:
    r, g, b, a = fallback
    if isinstance(color, str):
        s = color.strip()
        if s.startswith("#"):
            raw = s[1:]
            if len(raw) in (3, 4):
                r = int(raw[0] * 2, 16)
                g = int(raw[1] * 2, 16)
                b = int(raw[2] * 2, 16)
                a = int(raw[3] * 2, 16) if len(raw) == 4 else 255
            elif len(raw) in (6, 8):
                r = int(raw[0:2], 16)
                g = int(raw[2:4], 16)
                b = int(raw[4:6], 16)
                a = int(raw[6:8], 16) if len(raw) == 8 else 255
        elif s.lower().startswith("rgba(") or s.lower().startswith("rgb("):
            nums = re.findall(r"[\d.]+", s)
            if len(nums) >= 3:
                r = max(0, min(255, int(round(float(nums[0])))))
                g = max(0, min(255, int(round(float(nums[1])))))
                b = max(0, min(255, int(round(float(nums[2])))))
                a = (
                    max(0, min(255, int(round(float(nums[3]) * 255.0))))
                    if len(nums) >= 4
                    else 255
                )
    elif isinstance(color, dict):
        r = max(0, min(255, int(round(float(color.get("r", 1.0)) * 255))))
        g = max(0, min(255, int(round(float(color.get("g", 1.0)) * 255))))
        b = max(0, min(255, int(round(float(color.get("b", 1.0)) * 255))))
        a = max(0, min(255, int(round(float(color.get("a", 1.0)) * 255))))

    if opacity is not None:
        a = max(0, min(255, int(round(a * float(opacity)))))
    return (r, g, b, a)


def _parse_color_to_rgb(
    color: Any, fallback: tuple[int, int, int] = (255, 255, 255)
) -> tuple[int, int, int]:
    r, g, b, _ = _parse_color_to_rgba(color, fallback=(fallback[0], fallback[1], fallback[2], 255))
    return (r, g, b)


def _extract_primary_fill(node: dict[str, Any]) -> Optional[dict[str, Any]]:
    for fill in node.get("fills") or []:
        if fill.get("visible") is False:
            continue
        if fill.get("type") in ("SOLID", "GRADIENT_LINEAR"):
            return fill
    return None


def _extract_solid_fill_rgb(node: dict[str, Any]) -> Optional[tuple[int, int, int]]:
    fill = _extract_primary_fill(node)
    if fill and fill.get("type") == "SOLID":
        return _parse_color_to_rgb(fill.get("color"))
    return None


_FONT_CANDIDATES: dict[tuple[bool, bool], tuple[str, ...]] = {
    (False, False): (
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    (False, True): (
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    (True, False): (
        r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ),
    (True, True): (
        r"C:\Windows\Fonts\consolab.ttf",
        r"C:\Windows\Fonts\consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ),
}


@lru_cache(maxsize=128)
def _load_font(is_mono: bool, is_bold: bool, size_px: int) -> ImageFont.ImageFont:
    sz = max(6, min(128, int(size_px)))
    for path in _FONT_CANDIDATES.get((is_mono, is_bold), ()):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, sz)
            except OSError:
                continue
    return ImageFont.load_default()


def _corner_radius_px(corner_radius: Any, w: int, h: int) -> int:
    if isinstance(corner_radius, (int, float)) and corner_radius > 0:
        return min(int(round(float(corner_radius))), w // 2, h // 2)
    if isinstance(corner_radius, dict):
        vals = [
            float(corner_radius.get(k, 0.0))
            for k in ("topLeft", "topRight", "bottomRight", "bottomLeft")
        ]
        if vals and max(vals) > 0:
            return min(int(round(sum(vals) / 4.0)), w // 2, h // 2)
    return 0


def _render_linear_gradient_image(
    w: int,
    h: int,
    angle_deg: float,
    stops: list[dict[str, Any]],
) -> Image.Image:
    rad = math.radians(float(angle_deg) - 90.0)
    dx, dy = math.cos(rad), math.sin(rad)

    xs = np.linspace(-0.5, 0.5, max(1, w), dtype=np.float32)
    ys = np.linspace(-0.5, 0.5, max(1, h), dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    t = np.clip(gx * dx + gy * dy + 0.5, 0.0, 1.0)

    parsed_stops = sorted(
        [
            (
                float(st.get("position", 0.0)),
                np.array(_parse_color_to_rgba(st.get("color")), dtype=np.float32),
            )
            for st in stops
        ],
        key=lambda item: item[0],
    )
    if not parsed_stops:
        return Image.new("RGBA", (w, h), (255, 255, 255, 255))

    pos_arr = np.array([p for p, _ in parsed_stops], dtype=np.float32)
    col_arr = np.stack([c for _, c in parsed_stops], axis=0)  # (K, 4)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    for ch in range(4):
        out[:, :, ch] = np.clip(np.interp(t, pos_arr, col_arr[:, ch]), 0, 255).astype(
            np.uint8
        )
    return Image.fromarray(out, mode="RGBA")


def _sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = (
            mt**3 * p0[0]
            + 3 * mt**2 * t * p1[0]
            + 3 * mt * t**2 * p2[0]
            + t**3 * p3[0]
        )
        y = (
            mt**3 * p0[1]
            + 3 * mt**2 * t * p1[1]
            + 3 * mt * t**2 * p2[1]
            + t**3 * p3[1]
        )
        pts.append((x, y))
    return pts


def _sample_svg_arc(
    x1: float,
    y1: float,
    rx: float,
    ry: float,
    large_arc: int,
    sweep: int,
    x2: float,
    y2: float,
    steps: int = 24,
) -> list[tuple[float, float]]:
    rx = abs(rx)
    ry = abs(ry)
    if rx < 1e-4 or ry < 1e-4:
        return [(x2, y2)]
    dx2 = (x1 - x2) / 2.0
    dy2 = (y1 - y2) / 2.0
    lam = (dx2 * dx2) / (rx * rx) + (dy2 * dy2) / (ry * ry)
    if lam > 1.0:
        s = math.sqrt(lam)
        rx *= s
        ry *= s
    num = max(0.0, rx * rx * ry * ry - rx * rx * dy2 * dy2 - ry * ry * dx2 * dx2)
    den = max(1e-9, rx * rx * dy2 * dy2 + ry * ry * dx2 * dx2)
    coef = math.sqrt(num / den)
    if large_arc == sweep:
        coef = -coef
    cx = coef * (rx * dy2 / ry) + (x1 + x2) / 2.0
    cy = coef * (-ry * dx2 / rx) + (y1 + y2) / 2.0

    def _ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot = ux * vx + uy * vy
        mag = max(1e-9, math.hypot(ux, uy) * math.hypot(vx, vy))
        a = math.acos(max(-1.0, min(1.0, dot / mag)))
        return -a if (ux * vy - uy * vx) < 0 else a

    ux1, uy1 = (x1 - cx) / rx, (y1 - cy) / ry
    ux2, uy2 = (x2 - cx) / rx, (y2 - cy) / ry
    theta1 = _ang(1.0, 0.0, ux1, uy1)
    dtheta = _ang(ux1, uy1, ux2, uy2)
    if sweep == 0 and dtheta > 0:
        dtheta -= 2.0 * math.pi
    elif sweep == 1 and dtheta < 0:
        dtheta += 2.0 * math.pi

    pts: list[tuple[float, float]] = []
    n_steps = max(4, int(round(abs(dtheta) / (math.pi / 18.0))))
    n_steps = min(steps * 2, n_steps)
    for i in range(1, n_steps + 1):
        ang = theta1 + dtheta * (i / float(n_steps))
        pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
    return pts


_SVG_TOKEN_RE = re.compile(r"[MmLlHhVvCcAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _parse_svg_path_subpaths(d: str) -> list[tuple[list[tuple[float, float]], bool]]:
    tokens = _SVG_TOKEN_RE.findall(d)
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    curr_pts: list[tuple[float, float]] = []
    cur_x = cur_y = 0.0
    start_x = start_y = 0.0
    cmd = ""
    idx = 0

    def _next_f() -> float:
        nonlocal idx
        v = float(tokens[idx])
        idx += 1
        return v

    while idx < len(tokens):
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                if curr_pts:
                    subpaths.append((curr_pts, True))
                    curr_pts = []
                cur_x, cur_y = start_x, start_y
            continue

        if cmd in ("M", "m"):
            if curr_pts:
                subpaths.append((curr_pts, False))
                curr_pts = []
            nx, ny = _next_f(), _next_f()
            if cmd == "m":
                nx += cur_x
                ny += cur_y
            cur_x, cur_y = nx, ny
            start_x, start_y = nx, ny
            curr_pts.append((cur_x, cur_y))
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            nx, ny = _next_f(), _next_f()
            if cmd == "l":
                nx += cur_x
                ny += cur_y
            cur_x, cur_y = nx, ny
            curr_pts.append((cur_x, cur_y))
        elif cmd in ("H", "h"):
            nx = _next_f()
            cur_x = nx if cmd == "H" else cur_x + nx
            curr_pts.append((cur_x, cur_y))
        elif cmd in ("V", "v"):
            ny = _next_f()
            cur_y = ny if cmd == "V" else cur_y + ny
            curr_pts.append((cur_x, cur_y))
        elif cmd in ("C", "c"):
            if idx + 5 >= len(tokens):
                break
            x1, y1 = _next_f(), _next_f()
            x2, y2 = _next_f(), _next_f()
            x3, y3 = _next_f(), _next_f()
            if cmd == "c":
                x1 += cur_x
                y1 += cur_y
                x2 += cur_x
                y2 += cur_y
                x3 += cur_x
                y3 += cur_y
            curr_pts.extend(
                _sample_cubic_bezier((cur_x, cur_y), (x1, y1), (x2, y2), (x3, y3))
            )
            cur_x, cur_y = x3, y3
        elif cmd in ("A", "a"):
            if idx + 6 >= len(tokens):
                break
            rx, ry = _next_f(), _next_f()
            _rot = _next_f()
            la, sw = int(round(_next_f())), int(round(_next_f()))
            nx, ny = _next_f(), _next_f()
            if cmd == "a":
                nx += cur_x
                ny += cur_y
            curr_pts.extend(_sample_svg_arc(cur_x, cur_y, rx, ry, la, sw, nx, ny))
            cur_x, cur_y = nx, ny
        else:
            idx += 1

    if curr_pts:
        subpaths.append((curr_pts, False))
    return subpaths


def _rasterize_svg_to_rgba(
    svg_markup: str,
    width: int,
    height: int,
    fallback_rgb: tuple[int, int, int],
) -> Optional[Image.Image]:
    """
    Fast pure-Python SVG rasterizer supporting the primitives emitted by
    vision_pipeline (`path`, `rect`, `line`, `circle`, `polyline`, `polygon`,
    `linearGradient`) with zero native Cairo/resvg dependencies.
    """
    if width < 1 or height < 1 or not svg_markup.strip().lower().startswith("<svg"):
        return None
    try:
        root = ET.fromstring(svg_markup)
    except ET.ParseError:
        return None

    vb = root.attrib.get("viewBox", f"0 0 {width} {height}").replace(",", " ").split()
    if len(vb) == 4:
        vx, vy, vw, vh = (float(v) for v in vb)
    else:
        vx, vy, vw, vh = 0.0, 0.0, float(width), float(height)
    sx = float(width) / max(vw, 1e-4)
    sy = float(height) / max(vh, 1e-4)
    s_avg = 0.5 * (sx + sy)

    def _tx(x: float) -> float:
        return (x - vx) * sx

    def _ty(y: float) -> float:
        return (y - vy) * sy

    # Collect linearGradient primary stop color for translucent area fills
    grad_rgba: dict[str, tuple[int, int, int, int]] = {}
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "linearGradient" and "id" in elem.attrib:
            gid = elem.attrib["id"]
            for st in elem:
                if st.tag.split("}")[-1] == "stop":
                    sc = st.attrib.get("stop-color", "#10B981")
                    so = float(st.attrib.get("stop-opacity", "0.25"))
                    grad_rgba[gid] = _parse_color_to_rgba(sc, opacity=so * 0.6)
                    break

    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)

    def _resolve_paint(
        val: Optional[str],
        default_val: Optional[str],
        opacity_mult: float,
    ) -> Optional[tuple[int, int, int, int]]:
        raw = val if val is not None else default_val
        if not raw or raw.lower() == "none":
            return None
        if raw.startswith("url(#"):
            gid = raw[5:].rstrip(")")
            return grad_rgba.get(gid)
        return _parse_color_to_rgba(
            raw,
            fallback=(fallback_rgb[0], fallback_rgb[1], fallback_rgb[2], 255),
            opacity=opacity_mult,
        )

    root_fill = root.attrib.get("fill")
    root_stroke = root.attrib.get("stroke")
    root_sw = float(root.attrib.get("stroke-width", "1"))

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag in ("svg", "defs", "linearGradient", "stop", "g"):
            continue
        op = float(elem.attrib.get("opacity", "1.0"))
        fill_c = _resolve_paint(elem.attrib.get("fill"), root_fill, op)
        stroke_c = _resolve_paint(elem.attrib.get("stroke"), root_stroke, op)
        sw = max(1, int(round(float(elem.attrib.get("stroke-width", root_sw)) * s_avg)))

        if tag == "rect":
            rx1 = _tx(float(elem.attrib.get("x", "0")))
            ry1 = _ty(float(elem.attrib.get("y", "0")))
            rx2 = rx1 + float(elem.attrib.get("width", "0")) * sx
            ry2 = ry1 + float(elem.attrib.get("height", "0")) * sy
            if rx2 > rx1 and ry2 > ry1:
                draw.rectangle(
                    [rx1, ry1, rx2, ry2],
                    fill=fill_c,
                    outline=stroke_c,
                    width=sw if stroke_c else 0,
                )
        elif tag == "line":
            lx1 = _tx(float(elem.attrib.get("x1", "0")))
            ly1 = _ty(float(elem.attrib.get("y1", "0")))
            lx2 = _tx(float(elem.attrib.get("x2", "0")))
            ly2 = _ty(float(elem.attrib.get("y2", "0")))
            if stroke_c:
                draw.line([(lx1, ly1), (lx2, ly2)], fill=stroke_c, width=sw)
        elif tag == "circle":
            cx = _tx(float(elem.attrib.get("cx", "0")))
            cy = _ty(float(elem.attrib.get("cy", "0")))
            r = float(elem.attrib.get("r", "0")) * s_avg
            if r > 0:
                draw.ellipse(
                    [cx - r, cy - r, cx + r, cy + r],
                    fill=fill_c,
                    outline=stroke_c,
                    width=sw if stroke_c else 0,
                )
        elif tag in ("polyline", "polygon"):
            nums = [float(n) for n in re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)", elem.attrib.get("points", ""))]
            pts = [(_tx(nums[i]), _ty(nums[i + 1])) for i in range(0, len(nums) - 1, 2)]
            if len(pts) >= 2:
                if tag == "polygon" and fill_c and len(pts) >= 3:
                    draw.polygon(pts, fill=fill_c)
                if stroke_c:
                    draw.line(pts + ([pts[0]] if tag == "polygon" else []), fill=stroke_c, width=sw)
        elif tag == "path":
            d = elem.attrib.get("d", "")
            subpaths = _parse_svg_path_subpaths(d)
            fill_rule = elem.attrib.get("fill-rule", "").strip().lower()
            if fill_c and fill_rule == "evenodd" and len(subpaths) >= 2:
                eo_mask = np.zeros((height, width), dtype=bool)
                for pts_raw, _closed in subpaths:
                    pts = [(_tx(px), _ty(py)) for px, py in pts_raw]
                    if len(pts) < 3:
                        continue
                    sp_img = Image.new("L", (width, height), 0)
                    ImageDraw.Draw(sp_img).polygon(pts, fill=255)
                    eo_mask ^= np.asarray(sp_img, dtype=np.uint8) > 127
                if np.any(eo_mask):
                    path_rgba = np.zeros((height, width, 4), dtype=np.uint8)
                    path_rgba[eo_mask] = fill_c
                    layer.alpha_composite(Image.fromarray(path_rgba, mode="RGBA"))
                if stroke_c:
                    for pts_raw, closed in subpaths:
                        pts = [(_tx(px), _ty(py)) for px, py in pts_raw]
                        if len(pts) >= 2:
                            draw.line(pts + ([pts[0]] if closed else []), fill=stroke_c, width=sw)
            else:
                for pts_raw, closed in subpaths:
                    pts = [(_tx(px), _ty(py)) for px, py in pts_raw]
                    if len(pts) < 2:
                        continue
                    if fill_c and len(pts) >= 3:
                        draw.polygon(pts, fill=fill_c)
                    if stroke_c:
                        draw.line(pts + ([pts[0]] if closed else []), fill=stroke_c, width=sw)

    return layer


class PillowPreviewRenderer(PreviewRenderer):
    """
    High-fidelity deterministic CPU compositor using Pillow + NumPy.
    Supports solid & linear-gradient frames, rounded corners, strokes, subtle
    drop shadows, cropped IMAGE assets, parsed inline SVG vectors (charts &
    Bézier icons), and TrueType typography with mixed-color styledRanges.
    """

    def render(
        self,
        ir_doc: dict[str, Any],
        original_image: Optional[Image.Image] = None,
    ) -> Image.Image:
        canvas = ir_doc.get("canvas") or {}
        width = max(1, int(round(float(canvas.get("width", 800)))))
        height = max(1, int(round(float(canvas.get("height", 600)))))
        bg = _parse_color_to_rgb(canvas.get("backgroundColor", "#FFFFFF"))

        base = Image.new("RGBA", (width, height), (bg[0], bg[1], bg[2], 255))
        orig_rgb = original_image.convert("RGB") if original_image is not None else None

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
                fill = _extract_primary_fill(node)
                strokes = node.get("strokes") or []
                outline_rgba = (
                    _parse_color_to_rgba(
                        strokes[0].get("color"), opacity=strokes[0].get("opacity")
                    )
                    if strokes
                    else None
                )
                stroke_w = (
                    max(1, int(round(float(strokes[0].get("weight", 1)))))
                    if strokes and outline_rgba
                    else 0
                )
                rad = _corner_radius_px(node.get("cornerRadius"), w, h)

                # Composite DROP_SHADOW behind frame if present
                if w > 0 and h > 0:
                    for eff in node.get("effects") or []:
                        if eff.get("type") == "DROP_SHADOW" and eff.get("visible") is not False:
                            sh_rgba = _parse_color_to_rgba(
                                eff.get("color"), fallback=(15, 23, 42, 32)
                            )
                            off = eff.get("offset") or {}
                            ox = int(round(float(off.get("x", 0))))
                            oy = int(round(float(off.get("y", 4))))
                            blur_r = max(1.0, min(16.0, float(eff.get("radius", 6)) * 0.5))
                            pad = int(math.ceil(blur_r * 2.0)) + 2
                            sh_img = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
                            sdraw = ImageDraw.Draw(sh_img)
                            if rad > 0:
                                sdraw.rounded_rectangle(
                                    [pad, pad, pad + w, pad + h], radius=rad, fill=sh_rgba
                                )
                            else:
                                sdraw.rectangle([pad, pad, pad + w, pad + h], fill=sh_rgba)
                            sh_img = sh_img.filter(ImageFilter.GaussianBlur(radius=blur_r))
                            base.alpha_composite(sh_img, dest=(x1 + ox - pad, y1 + oy - pad))

                if (fill is not None or outline_rgba is not None) and w > 0 and h > 0:
                    if fill is not None and fill.get("type") == "GRADIENT_LINEAR":
                        grad_img = _render_linear_gradient_image(
                            w,
                            h,
                            float(fill.get("angle") or 0.0),
                            list(fill.get("stops") or []),
                        )
                        if rad > 0:
                            mask = Image.new("L", (w, h), 0)
                            ImageDraw.Draw(mask).rounded_rectangle(
                                [0, 0, w - 1, h - 1], radius=rad, fill=255
                            )
                            grad_img.putalpha(mask)
                        base.alpha_composite(grad_img, dest=(x1, y1))
                        if outline_rgba:
                            draw = ImageDraw.Draw(base)
                            if rad > 0:
                                draw.rounded_rectangle(
                                    [x1, y1, x2, y2],
                                    radius=rad,
                                    outline=outline_rgba,
                                    width=stroke_w,
                                )
                            else:
                                draw.rectangle(
                                    [x1, y1, x2, y2],
                                    outline=outline_rgba,
                                    width=stroke_w,
                                )
                    else:
                        node_opacity = float(node.get("opacity", 1.0))
                        fill_op = fill.get("opacity") if fill else None
                        eff_op = (
                            node_opacity * float(fill_op)
                            if fill_op is not None
                            else node_opacity
                        )
                        fill_rgba = (
                            _parse_color_to_rgba(
                                fill.get("color"),
                                opacity=eff_op if eff_op < 1.0 else None,
                            )
                            if fill
                            else None
                        )
                        draw = ImageDraw.Draw(base, "RGBA")
                        if rad > 0:
                            draw.rounded_rectangle(
                                [x1, y1, x2, y2],
                                radius=rad,
                                fill=fill_rgba,
                                outline=outline_rgba,
                                width=stroke_w,
                            )
                        else:
                            draw.rectangle(
                                [x1, y1, x2, y2],
                                fill=fill_rgba,
                                outline=outline_rgba,
                                width=stroke_w,
                            )

                for child in node.get("children") or []:
                    if isinstance(child, dict):
                        draw_node(child)

            elif ntype == "IMAGE":
                if w > 0 and h > 0:
                    rad = _corner_radius_px(node.get("cornerRadius"), w, h)
                    if orig_rgb is not None:
                        cb = node.get("cropBox") or bounds
                        cx1 = max(0, min(orig_rgb.width - 1, int(round(float(cb.get("x", x1))))))
                        cy1 = max(0, min(orig_rgb.height - 1, int(round(float(cb.get("y", y1))))))
                        cx2 = max(cx1 + 1, min(orig_rgb.width, int(round(float(cb.get("x", x1)) + float(cb.get("width", w))))))
                        cy2 = max(cy1 + 1, min(orig_rgb.height, int(round(float(cb.get("y", y1)) + float(cb.get("height", h))))))
                        crop = orig_rgb.crop((cx1, cy1, cx2, cy2)).resize(
                            (w, h), Image.Resampling.BILINEAR
                        ).convert("RGBA")
                        if rad > 0:
                            mask = Image.new("L", (w, h), 0)
                            ImageDraw.Draw(mask).rounded_rectangle(
                                [0, 0, w - 1, h - 1], radius=rad, fill=255
                            )
                            crop.putalpha(mask)
                        base.alpha_composite(crop, dest=(x1, y1))
                    else:
                        fill_rgb = _extract_solid_fill_rgb(node) or (203, 213, 225)
                        draw = ImageDraw.Draw(base)
                        draw.rectangle(
                            [x1, y1, x2, y2],
                            fill=(fill_rgb[0], fill_rgb[1], fill_rgb[2], 255),
                        )

            elif ntype == "VECTOR":
                if w > 0 and h > 0:
                    color = _parse_color_to_rgb(
                        node.get("color"), fallback=(15, 23, 42)
                    )
                    svg = node.get("svgPath")
                    rendered_svg = (
                        _rasterize_svg_to_rgba(svg, w, h, color)
                        if isinstance(svg, str) and svg.strip().lower().startswith("<svg")
                        else None
                    )
                    if rendered_svg is not None:
                        base.alpha_composite(rendered_svg, dest=(x1, y1))
                    else:
                        draw = ImageDraw.Draw(base)
                        draw.rectangle(
                            [x1, y1, x2, y2],
                            fill=(color[0], color[1], color[2], 255),
                        )

            elif ntype == "TEXT":
                text_rgb = _extract_solid_fill_rgb(node) or _parse_color_to_rgb(
                    node.get("color"), fallback=(15, 23, 42)
                )
                chars = str(node.get("characters", ""))
                if chars:
                    font_size = int(round(float(node.get("fontSize", 14.0))))
                    font_weight = int(node.get("fontWeight") or 400)
                    font_family = str(node.get("fontFamily", "Inter")).lower()
                    is_mono = "mono" in font_family
                    is_bold = font_weight >= 600
                    font = _load_font(is_mono, is_bold, font_size)
                    draw = ImageDraw.Draw(base)
                    txt_w = float(draw.textlength(chars, font=font))
                    h_align = str(node.get("textAlignHorizontal") or "LEFT").upper()
                    draw_x = float(x1)
                    if h_align == "CENTER" and w > txt_w:
                        draw_x = float(x1) + (float(w) - txt_w) * 0.5
                    elif h_align == "RIGHT" and w > txt_w:
                        draw_x = float(x1) + (float(w) - txt_w)
                    styled_ranges = node.get("styledRanges") or []
                    if styled_ranges:
                        # Build per-character colors and draw contiguous segments
                        char_cols = [(text_rgb[0], text_rgb[1], text_rgb[2], 255)] * len(chars)
                        for sr in styled_ranges:
                            s_i = max(0, min(len(chars), int(sr.get("start", 0))))
                            e_i = max(s_i, min(len(chars), int(sr.get("end", 0))))
                            if sr.get("color"):
                                col = _parse_color_to_rgba(sr.get("color"))
                                for ci in range(s_i, e_i):
                                    char_cols[ci] = col
                        cursor_x = draw_x
                        seg_start = 0
                        while seg_start < len(chars):
                            seg_col = char_cols[seg_start]
                            seg_end = seg_start + 1
                            while seg_end < len(chars) and char_cols[seg_end] == seg_col:
                                seg_end += 1
                            seg_txt = chars[seg_start:seg_end]
                            draw.text((cursor_x, y1), seg_txt, fill=seg_col, font=font)
                            cursor_x += float(draw.textlength(seg_txt, font=font))
                            seg_start = seg_end
                    else:
                        draw.text(
                            (draw_x, y1),
                            chars,
                            fill=(text_rgb[0], text_rgb[1], text_rgb[2], 255),
                            font=font,
                        )
                    deco = str(node.get("textDecoration") or "NONE").upper()
                    if deco in ("STRIKETHROUGH", "UNDERLINE") and txt_w >= 2.0:
                        try:
                            gb = font.getbbox(chars)
                            gy0, gy1 = float(gb[1]), float(gb[3])
                        except Exception:
                            gy0, gy1 = 0.0, float(font_size)
                        line_w = max(1, int(round(font_size / 12.0)))
                        line_y = (
                            int(round(y1 + (gy0 + gy1) * 0.54))
                            if deco == "STRIKETHROUGH"
                            else int(round(y1 + gy1 + 1.0))
                        )
                        draw.line(
                            [(draw_x, line_y), (draw_x + txt_w, line_y)],
                            fill=(text_rgb[0], text_rgb[1], text_rgb[2], 255),
                            width=line_w,
                        )

        root = ir_doc.get("root")
        if isinstance(root, dict):
            draw_node(root)

        return base.convert("RGB")


class PlaywrightPreviewRenderer(PreviewRenderer):
    """
    Headless Chromium renderer using Playwright (lazy-imported so CI and
    CPU-only environments do not require browser binaries).
    """

    def render(
        self,
        ir_doc: dict[str, Any],
        original_image: Optional[Image.Image] = None,
    ) -> Image.Image:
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
