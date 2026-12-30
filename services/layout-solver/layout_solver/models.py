from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

ElementKind = Literal[
    "CONTAINER", "BUTTON", "TEXT", "IMAGE", "ICON", "INPUT", "CHART"
]
LayoutMode = Literal["NONE", "HORIZONTAL", "VERTICAL"]
PrimaryAxisAlignItems = Literal["MIN", "CENTER", "MAX", "SPACE_BETWEEN"]
CounterAxisAlignItems = Literal["MIN", "CENTER", "MAX"]


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float = Field(ge=0.0)
    height: float = Field(ge=0.0)

    @property
    def x2(self) -> float:
        return self.x + self.width

    @property
    def y2(self) -> float:
        return self.y + self.height

    @property
    def cx(self) -> float:
        return self.x + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.y + self.height / 2.0

    @property
    def area(self) -> float:
        return self.width * self.height


class GradientStopHint(BaseModel):
    position: float = Field(ge=0.0, le=1.0)
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")


class LinearGradientHint(BaseModel):
    angle: float
    stops: list[GradientStopHint] = Field(min_length=2)


class DropShadowHint(BaseModel):
    color: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    opacity: float = Field(ge=0.0, le=1.0)
    offset_x: float = 0.0
    offset_y: float = 4.0
    radius: float = Field(ge=0.0)


class TextStyleRun(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    color: Optional[str] = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    font_weight: Optional[int] = Field(default=None, ge=100, le=900)


class SampledColors(BaseModel):
    background_hex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    foreground_hex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    stroke_hex: Optional[str] = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    is_gradient: bool = False
    gradient: Optional[LinearGradientHint] = None
    drop_shadow: Optional[DropShadowHint] = None


class OCRRegion(BaseModel):
    text: str
    bounds: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    text_decoration: Optional[Literal["NONE", "UNDERLINE", "STRIKETHROUGH"]] = None


class DetectedElement(BaseModel):
    id: str = Field(min_length=1)
    kind: ElementKind
    bounds: BoundingBox
    confidence: float = Field(ge=0.0, le=1.0)
    text: Optional[str] = None
    colors: Optional[SampledColors] = None
    stroke_hex: Optional[str] = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    corner_radius: Optional[float] = Field(default=None, ge=0.0)
    svg_path: Optional[str] = None
    icon_name: Optional[str] = None
    font_size_hint: Optional[float] = Field(default=None, gt=0.0)
    font_weight_hint: Optional[int] = Field(default=None, ge=100, le=900)
    font_family_hint: Optional[str] = None
    text_decoration_hint: Optional[Literal["NONE", "UNDERLINE", "STRIKETHROUGH"]] = None
    text_align_hint: Optional[Literal["LEFT", "CENTER", "RIGHT"]] = None
    is_illustration: bool = False
    styled_runs: list[TextStyleRun] = Field(default_factory=list)
    parent_id: Optional[str] = None
    children_ids: list[str] = Field(default_factory=list)


class VisionExtractionResult(BaseModel):
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    canvas_background_hex: str = Field(pattern=r"^#[0-9A-Fa-f]{6}$")
    ui_scale: float = Field(default=1.0, gt=0.0)
    elements: list[DetectedElement] = Field(default_factory=list)
    ocr_regions: list[OCRRegion] = Field(default_factory=list)
    root_element_ids: list[str] = Field(default_factory=list)


def normalize_extraction(extraction: Any) -> VisionExtractionResult:
    if isinstance(extraction, VisionExtractionResult):
        return extraction
    if hasattr(extraction, "model_dump"):
        return VisionExtractionResult.model_validate(extraction.model_dump())
    return VisionExtractionResult.model_validate(extraction)


class SemanticAnnotation(BaseModel):
    element_id: str
    name: str
    role: str
    icon_library: Optional[str] = None
    icon_name: Optional[str] = None


class SemanticMap(BaseModel):
    annotations: dict[str, SemanticAnnotation] = Field(default_factory=dict)

    def get(self, element_id: str) -> Optional[SemanticAnnotation]:
        return self.annotations.get(element_id)


class PaddingBox(BaseModel):
    top: float = Field(default=0.0, ge=0.0)
    right: float = Field(default=0.0, ge=0.0)
    bottom: float = Field(default=0.0, ge=0.0)
    left: float = Field(default=0.0, ge=0.0)


class AutoLayoutProps(BaseModel):
    layout_mode: LayoutMode = "NONE"
    primary_axis_align_items: PrimaryAxisAlignItems = "MIN"
    counter_axis_align_items: CounterAxisAlignItems = "MIN"
    item_spacing: float = Field(default=0.0, ge=0.0)
    padding: PaddingBox = Field(default_factory=PaddingBox)


class SolvedNode(BaseModel):
    id: str
    kind: Literal["FRAME", "TEXT", "IMAGE", "VECTOR"]
    bounds: BoundingBox
    element: Optional[DetectedElement] = None
    auto_layout: Optional[AutoLayoutProps] = None
    children: list[SolvedNode] = Field(default_factory=list)
    synthetic: bool = False


SolvedNode.model_rebuild()
