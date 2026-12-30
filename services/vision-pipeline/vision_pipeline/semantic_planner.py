from __future__ import annotations

import base64
import json
import re
import socket
import time
from collections.abc import Callable
from io import BytesIO
from typing import Any, Literal, Optional
from urllib.parse import urlparse

import httpx
from PIL import Image
from pydantic import BaseModel, Field

from vision_pipeline.models import BoundingBox, DetectedElement, ElementKind
from vision_pipeline.runtime import RuntimeConfig, resolve_device

SemanticRole = Literal[
    "ROOT",
    "TOP_BAR",
    "SIDEBAR",
    "MAIN_CONTENT",
    "BOTTOM_NAV",
    "MODAL_SCRIM",
    "MODAL_CARD",
    "IMAGE",
    "CHART",
    "CARD",
    "BUTTON",
    "INPUT",
    "GRID_CELL",
    "CODE_BLOCK",
    "ICON",
    "DIVIDER",
    "CONTAINER",
]

_ROLE_TO_KIND: dict[str, ElementKind] = {
    "IMAGE": "IMAGE",
    "CHART": "CHART",
    "BUTTON": "BUTTON",
    "INPUT": "INPUT",
    "ICON": "ICON",
    "CARD": "CONTAINER",
    "GRID_CELL": "CONTAINER",
    "CODE_BLOCK": "CONTAINER",
    "DIVIDER": "CONTAINER",
    "TOP_BAR": "CONTAINER",
    "SIDEBAR": "CONTAINER",
    "MAIN_CONTENT": "CONTAINER",
    "BOTTOM_NAV": "CONTAINER",
    "MODAL_SCRIM": "CONTAINER",
    "MODAL_CARD": "CONTAINER",
    "CONTAINER": "CONTAINER",
    "ROOT": "CONTAINER",
}

_VALID_ROLES = frozenset(_ROLE_TO_KIND.keys())

_SEMANTIC_PLANNER_PROMPT = """You are a UI layout segmentation engine.
Analyze the screenshot ({width}x{height} pixels) and output ONLY valid JSON (no prose, no markdown fences) describing the semantic layout tree.

Schema:
{{
  "role": "ROOT",
  "name": "Root Canvas",
  "bbox": [0, 0, {width}, {height}],
  "children": [
    {{
      "role": "TOP_BAR | SIDEBAR | MAIN_CONTENT | BOTTOM_NAV | MODAL_SCRIM | MODAL_CARD | IMAGE | CHART | CARD | BUTTON | INPUT | GRID_CELL | CODE_BLOCK | ICON | DIVIDER",
      "name": "Short semantic name",
      "bbox": [x1, y1, x2, y2],
      "children": []
    }}
  ]
}}

Rules:
- All bbox coordinates MUST be pixel integers [x1, y1, x2, y2] within [0..{width}] x [0..{height}] with x2 > x1 and y2 > y1.
- Mark every photograph, product shot, hero banner image, avatar, or background map as a leaf IMAGE node (NEVER mark the entire screen as IMAGE; an IMAGE must only cover the actual visual photo/map region).
- Mark calendar/table cells as GRID_CELL (never BUTTON or INPUT).
- Mark source code or terminal panes as CODE_BLOCK.
- Mark modal overlays as MODAL_SCRIM containing MODAL_CARD.
"""


class SemanticNode(BaseModel):
    id: str = Field(min_length=1)
    role: SemanticRole = "CONTAINER"
    name: str = "Container"
    bbox_norm: tuple[float, float, float, float]
    children: list[SemanticNode] = Field(default_factory=list)


class SemanticPlan(BaseModel):
    root: SemanticNode
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    model: str = ""


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        cleaned = cleaned[first_brace : last_brace + 1]
    return cleaned


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _collect_raw_coords(raw: Any, xs: list[float], ys: list[float]) -> None:
    if not isinstance(raw, dict):
        return
    bbox = raw.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        try:
            vals = [float(v) for v in bbox[:4]]
            xs.extend([vals[0], vals[2]])
            ys.extend([vals[1], vals[3]])
        except (TypeError, ValueError):
            pass
    for ch in raw.get("children") or []:
        _collect_raw_coords(ch, xs, ys)


def _infer_coord_scales(
    payload: dict[str, Any],
    sent_width: int,
    sent_height: int,
) -> tuple[float, float]:
    """
    Auto-detect whether the VLM emitted normalized [0, 1] floats, [0, 1000]
    normalized integers, or pixel coordinates in [0, sent_width] x [0, sent_height].
    Prevents pixel coordinates like [0, 0, 780, 560] from being clamped to [0, 0, 1, 1].
    """
    xs: list[float] = []
    ys: list[float] = []
    _collect_raw_coords(payload, xs, ys)
    if not xs or not ys:
        return 1.0, 1.0

    max_x = max(xs)
    max_y = max(ys)
    max_all = max(max_x, max_y)

    # Case 1: Already normalized [0.0, 1.0]
    if max_all <= 1.05:
        return 1.0, 1.0

    # Case 2: Pixel coordinates matching the sent image dimensions
    sw = max(1.0, float(sent_width))
    sh = max(1.0, float(sent_height))
    if max_x <= sw * 1.08 and max_y <= sh * 1.08:
        # Distinguish [0, 1000] normalized space vs pixel space when image aspect != 1
        if (
            950.0 <= max_x <= 1005.0
            and 950.0 <= max_y <= 1005.0
            and abs(sw - sh) > 120.0
        ):
            return 1000.0, 1000.0
        return sw, sh

    # Case 3: Generic [0, 1000] normalized integer coordinates
    if max_all <= 1005.0:
        return 1000.0, 1000.0

    # Fallback: scale by observed maxima
    return max(sw, max_x), max(sh, max_y)


def _parse_semantic_node(
    raw: dict[str, Any],
    counter: list[int],
    scale_x: float,
    scale_y: float,
    default_role: SemanticRole = "CONTAINER",
) -> Optional[SemanticNode]:
    if not isinstance(raw, dict):
        return None
    raw_role = str(raw.get("role", default_role)).strip().upper().replace(" ", "_")
    role: SemanticRole = raw_role if raw_role in _VALID_ROLES else default_role  # type: ignore[assignment]
    raw_bbox = raw.get("bbox")
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
        if role == "ROOT":
            raw_bbox = [0.0, 0.0, scale_x, scale_y]
        else:
            return None
    try:
        x1 = _clamp01(float(raw_bbox[0]) / scale_x)
        y1 = _clamp01(float(raw_bbox[1]) / scale_y)
        x2 = _clamp01(float(raw_bbox[2]) / scale_x)
        y2 = _clamp01(float(raw_bbox[3]) / scale_y)
    except (TypeError, ValueError):
        return None
    if x2 <= x1 + 1e-4 or y2 <= y1 + 1e-4:
        return None

    # Guard: a full-canvas (>= 72% area) node is never an atomic IMAGE leaf;
    # demote it to CONTAINER so it can never wipe out the whole screen.
    area_frac = (x2 - x1) * (y2 - y1)
    if role == "IMAGE" and area_frac >= 0.72:
        role = "CONTAINER"

    counter[0] += 1
    node_id = str(raw.get("id") or f"sem-{counter[0]}")
    name = str(raw.get("name") or role.title().replace("_", " ")).strip()[:64] or "Region"

    # Photo Protection: IMAGE nodes are always atomic leaves
    children: list[SemanticNode] = []
    if role != "IMAGE":
        for ch in raw.get("children") or []:
            parsed_ch = _parse_semantic_node(ch, counter, scale_x, scale_y)
            if parsed_ch is not None:
                children.append(parsed_ch)

    return SemanticNode(
        id=node_id,
        role=role,
        name=name,
        bbox_norm=(round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
        children=children,
    )


def parse_semantic_plan_json(
    raw_text: str,
    image_width: int,
    image_height: int,
    model: str = "",
    *,
    sent_width: Optional[int] = None,
    sent_height: Optional[int] = None,
) -> Optional[SemanticPlan]:
    """Parse raw VLM JSON text into a validated `SemanticPlan`."""
    try:
        payload = json.loads(_strip_json_fences(raw_text))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    sw = sent_width or image_width
    sh = sent_height or image_height
    scale_x, scale_y = _infer_coord_scales(payload, sw, sh)
    counter = [0]
    root = _parse_semantic_node(
        payload, counter, scale_x, scale_y, default_role="ROOT"
    )
    if root is None:
        return None
    return SemanticPlan(
        root=root,
        image_width=image_width,
        image_height=image_height,
        model=model,
    )


def plan_to_elements(plan: SemanticPlan) -> list[DetectedElement]:
    """
    Flatten a `SemanticPlan` (excluding the synthetic ROOT canvas) into pixel-space
    `DetectedElement` instances ready for SAM 2.1 box refinement and merging.
    """
    elements: list[DetectedElement] = []
    w = float(plan.image_width)
    h = float(plan.image_height)

    def walk(node: SemanticNode, is_root: bool) -> None:
        if not is_root:
            x1, y1, x2, y2 = node.bbox_norm
            px = round(x1 * w, 2)
            py = round(y1 * h, 2)
            pw = round(max(1.0, (x2 - x1) * w), 2)
            ph = round(max(1.0, (y2 - y1) * h), 2)
            kind = _ROLE_TO_KIND.get(node.role, "CONTAINER")
            elements.append(
                DetectedElement(
                    id=node.id,
                    kind=kind,
                    bounds=BoundingBox(x=px, y=py, width=pw, height=ph),
                    confidence=0.92,
                )
            )
        if node.role != "IMAGE":
            for child in node.children:
                walk(child, is_root=False)

    walk(plan.root, is_root=True)
    return elements


def _encode_image_b64(image: Image.Image, max_dim: int = 1280) -> tuple[str, int, int]:
    rgb = image.convert("RGB")
    if max(rgb.size) > max_dim:
        scale = max_dim / float(max(rgb.size))
        rgb = rgb.resize(
            (max(1, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale)))),
            Image.Resampling.LANCZOS,
        )
    buf = BytesIO()
    rgb.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii"), rgb.width, rgb.height


_UNREACHABLE_VLM_CACHE: dict[str, float] = {}


def _is_vlm_endpoint_reachable(base_url: str, probe_timeout: float = 0.25) -> bool:
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").strip().lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return True
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    key = f"{host}:{port}"
    now = time.monotonic()
    exp = _UNREACHABLE_VLM_CACHE.get(key)
    if exp is not None and now < exp:
        return False
    try:
        with socket.create_connection((host, port), timeout=probe_timeout):
            _UNREACHABLE_VLM_CACHE.pop(key, None)
            return True
    except OSError:
        _UNREACHABLE_VLM_CACHE[key] = now + 5.0
        return False


class SemanticLayoutPlanner:
    """
    Local VLM semantic layout brain powered by `Qwen2.5-VL-7B-Instruct` via a
    local OpenAI-compatible endpoint (Ollama or llama.cpp server).

    Degrades gracefully (returns `None`) when VLM is disabled or the local HTTP
    server is unreachable so deterministic CPU grounding always succeeds.
    """

    def __init__(
        self,
        runtime: Optional[RuntimeConfig] = None,
        call_fn: Optional[Callable[[str, str], str]] = None,
    ) -> None:
        self.runtime = runtime or resolve_device()
        self._call_fn = call_fn

    def _query_local_vlm(self, prompt: str, image_b64: str) -> Optional[str]:
        if self._call_fn is not None:
            return self._call_fn(prompt, image_b64)
        if not self.runtime.vlm_enabled or not _is_vlm_endpoint_reachable(self.runtime.vlm_url):
            return None

        endpoint = f"{self.runtime.vlm_url}/chat/completions"
        payload = {
            "model": self.runtime.vlm_model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                        },
                    ],
                }
            ],
        }
        try:
            with httpx.Client(timeout=self.runtime.vlm_timeout_sec) as client:
                resp = client.post(endpoint, json=payload)
                resp.raise_for_status()
                data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return None
            return str(choices[0].get("message", {}).get("content", "")).strip() or None
        except Exception:
            return None

    def plan(self, image: Image.Image) -> Optional[SemanticPlan]:
        width, height = image.size
        if width <= 0 or height <= 0:
            return None
        image_b64, sent_w, sent_h = _encode_image_b64(image)
        prompt = _SEMANTIC_PLANNER_PROMPT.format(width=sent_w, height=sent_h)
        raw_text = self._query_local_vlm(prompt, image_b64)
        if not raw_text:
            return None
        return parse_semantic_plan_json(
            raw_text,
            image_width=width,
            image_height=height,
            model=self.runtime.vlm_model,
            sent_width=sent_w,
            sent_height=sent_h,
        )
