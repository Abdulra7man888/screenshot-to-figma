from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

ElementKind = Literal[
    "CONTAINER", "BUTTON", "TEXT", "IMAGE", "ICON", "INPUT", "CHART"
]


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
