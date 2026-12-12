from __future__ import annotations

import base64
import json
import os
from abc import ABC, abstractmethod
from typing import Any, Optional

from layout_solver.models import (
    DetectedElement,
    SemanticAnnotation,
    SemanticMap,
    VisionExtractionResult,
    normalize_extraction,
)


class SemanticGrouper(ABC):
    @abstractmethod
    def group(
        self,
        extraction: Any,
        screenshot_bytes: Optional[bytes] = None,
    ) -> SemanticMap:
        """Assign semantic names, roles, and optional icon library matches."""


def _infer_icon_name(
    el: DetectedElement,
    canvas_w: int,
    canvas_h: int,
) -> str:
    if el.bounds.y < canvas_h * 0.15 and el.bounds.x < canvas_w * 0.15:
        return "menu"
    if el.bounds.y < canvas_h * 0.15 and el.bounds.x > canvas_w * 0.75:
        return "search"
    if el.bounds.x > canvas_w * 0.75:
        return "chevron-right"
    return "circle"


def _is_dark_hex(hex_color: str) -> bool:
    raw = hex_color.lstrip("#")
    if len(raw) != 6:
        return False
    r = int(raw[0:2], 16)
    g = int(raw[2:4], 16)
    b = int(raw[4:6], 16)
    return (0.2126 * r + 0.7152 * g + 0.0722 * b) < 140.0


class HeuristicSemanticGrouper(SemanticGrouper):
    """
    Deterministic rule-based semantic grouper using element kind, aspect ratio,
    position, and text presence. Runs completely offline with zero API keys.
    """

    def group(
        self,
        extraction: Any,
        screenshot_bytes: Optional[bytes] = None,
    ) -> SemanticMap:
        ext: VisionExtractionResult = normalize_extraction(extraction)
        annotations: dict[str, SemanticAnnotation] = {}
        role_counters: dict[str, int] = {}

        def next_name(role: str, label: Optional[str] = None) -> str:
            if label:
                cleaned = " ".join(label.strip().split())
                if cleaned:
                    return cleaned[:32]
            count = role_counters.get(role, 0) + 1
            role_counters[role] = count
            return role if count == 1 else f"{role} {count}"

        for el in ext.elements:
            b = el.bounds
            w_ratio = b.width / max(ext.image_width, 1)
            y_ratio = b.y / max(ext.image_height, 1)

            if el.kind == "CONTAINER":
                if y_ratio <= 0.12 and w_ratio >= 0.7 and b.height <= 120:
                    role = "Navbar"
                elif w_ratio >= 0.45 and b.height >= 160 and el.children_ids:
                    role = "HeroCard"
                else:
                    role = "Card" if el.children_ids else "Container"
                annotations[el.id] = SemanticAnnotation(
                    element_id=el.id,
                    name=next_name(role),
                    role=role,
                )
            elif el.kind == "BUTTON":
                bg = el.colors.background_hex if el.colors else "#2563EB"
                if w_ratio >= 0.45:
                    role = "Row"
                else:
                    role = "PrimaryButton" if _is_dark_hex(bg) else "SecondaryButton"
                annotations[el.id] = SemanticAnnotation(
                    element_id=el.id,
                    name=next_name(role, el.text),
                    role=role,
                )
            elif el.kind == "INPUT":
                annotations[el.id] = SemanticAnnotation(
                    element_id=el.id,
                    name=next_name("InputField", el.text),
                    role="InputField",
                )
            elif el.kind == "IMAGE":
                aspect = b.width / max(b.height, 1.0)
                role = (
                    "Avatar"
                    if b.width <= 96 and b.height <= 96 and 0.8 <= aspect <= 1.25
                    else "Image"
                )
                annotations[el.id] = SemanticAnnotation(
                    element_id=el.id,
                    name=next_name(role),
                    role=role,
                )
            elif el.kind == "ICON":
                icon_name = el.icon_name or _infer_icon_name(
                    el, ext.image_width, ext.image_height
                )
                annotations[el.id] = SemanticAnnotation(
                    element_id=el.id,
                    name=next_name("Icon", icon_name),
                    role="Icon",
                    icon_library="lucide",
                    icon_name=icon_name,
                )
            elif el.kind == "CHART":
                annotations[el.id] = SemanticAnnotation(
                    element_id=el.id,
                    name=next_name("Chart"),
                    role="Chart",
                )
            else:  # TEXT
                role = "Heading" if b.height >= 26 else "BodyText"
                annotations[el.id] = SemanticAnnotation(
                    element_id=el.id,
                    name=next_name(role, el.text),
                    role=role,
                )

        return SemanticMap(annotations=annotations)


class OpenAIVLMGrouper(SemanticGrouper):
    """
    Optional Vision-Language Model semantic grouper using OpenAI's API.
    Lazy-imports `openai` and falls back to HeuristicSemanticGrouper if no API
    key is configured and `fallback_to_heuristic=True`.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        fallback_to_heuristic: bool = True,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self.fallback_to_heuristic = fallback_to_heuristic
        self._heuristic = HeuristicSemanticGrouper()

    def group(
        self,
        extraction: Any,
        screenshot_bytes: Optional[bytes] = None,
    ) -> SemanticMap:
        ext = normalize_extraction(extraction)
        if not self.api_key:
            if self.fallback_to_heuristic:
                return self._heuristic.group(ext, screenshot_bytes)
            raise RuntimeError(
                "OPENAI_API_KEY is not configured for OpenAIVLMGrouper."
            )

        from openai import OpenAI  # type: ignore[import-not-found]

        client = OpenAI(api_key=self.api_key)
        box_summary = [
            {
                "id": el.id,
                "kind": el.kind,
                "bounds": el.bounds.model_dump(),
                "text": el.text,
            }
            for el in ext.elements
        ]

        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Return JSON mapping each element id to "
                    "{name, role, icon_library, icon_name} for this UI:\n"
                    + json.dumps(box_summary)
                ),
            }
        ]
        if screenshot_bytes:
            b64 = base64.b64encode(screenshot_bytes).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )

        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_object"},
        )
        raw_text = response.choices[0].message.content or "{}"
        parsed = json.loads(raw_text)

        fallback_map = self._heuristic.group(ext, screenshot_bytes)
        annotations = dict(fallback_map.annotations)
        for el_id, info in parsed.items():
            if isinstance(info, dict) and el_id in annotations:
                annotations[el_id] = SemanticAnnotation(
                    element_id=el_id,
                    name=str(info.get("name") or annotations[el_id].name),
                    role=str(info.get("role") or annotations[el_id].role),
                    icon_library=info.get("icon_library")
                    or annotations[el_id].icon_library,
                    icon_name=info.get("icon_name")
                    or annotations[el_id].icon_name,
                )

        return SemanticMap(annotations=annotations)
