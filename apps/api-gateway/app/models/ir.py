from __future__ import annotations

import re
from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, Field, StringConstraints, model_validator

# ---------------------------------------------------------------------------
# Primitives & Geometry
# ---------------------------------------------------------------------------

HEX_COLOR_PATTERN = (
    r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$"
)
_RGB_CHANNEL = r"(?:25[0-5]|2[0-4]\d|1?\d?\d)"
_ALPHA_CHANNEL = r"(?:0|1|0?\.\d+|1\.0+)"
RGBA_COLOR_PATTERN = (
    rf"^(?:rgb\(\s*{_RGB_CHANNEL}\s*,\s*{_RGB_CHANNEL}\s*,\s*{_RGB_CHANNEL}\s*\)"
    rf"|rgba\(\s*{_RGB_CHANNEL}\s*,\s*{_RGB_CHANNEL}\s*,\s*{_RGB_CHANNEL}\s*,\s*{_ALPHA_CHANNEL}\s*\))$"
)

HexColor = Annotated[str, StringConstraints(pattern=HEX_COLOR_PATTERN)]
RgbaStringColor = Annotated[str, StringConstraints(pattern=RGBA_COLOR_PATTERN)]


class RgbaObjectColor(BaseModel):
    r: float = Field(ge=0.0, le=1.0)
    g: float = Field(ge=0.0, le=1.0)
    b: float = Field(ge=0.0, le=1.0)
    a: float = Field(default=1.0, ge=0.0, le=1.0)


Color = Union[HexColor, RgbaStringColor, RgbaObjectColor]


class Bounds(BaseModel):
    x: float
    y: float
    width: float = Field(ge=0.0)
    height: float = Field(ge=0.0)


class Padding(BaseModel):
    top: float = Field(default=0.0, ge=0.0)
    right: float = Field(default=0.0, ge=0.0)
    bottom: float = Field(default=0.0, ge=0.0)
    left: float = Field(default=0.0, ge=0.0)


class CornerRadii(BaseModel):
    topLeft: float = Field(ge=0.0)
    topRight: float = Field(ge=0.0)
    bottomRight: float = Field(ge=0.0)
    bottomLeft: float = Field(ge=0.0)


CornerRadius = Union[Annotated[float, Field(ge=0.0)], CornerRadii]

# ---------------------------------------------------------------------------
# Visual Styling: Fills, Strokes, Effects
# ---------------------------------------------------------------------------

ImageScaleMode = Literal["FILL", "FIT", "CROP", "TILE"]


class GradientStop(BaseModel):
    position: float = Field(ge=0.0, le=1.0)
    color: Color


class SolidFill(BaseModel):
    type: Literal["SOLID"] = "SOLID"
    color: Color
    opacity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    visible: Optional[bool] = None


class LinearGradientFill(BaseModel):
    type: Literal["GRADIENT_LINEAR"] = "GRADIENT_LINEAR"
    angle: Optional[float] = None
    stops: list[GradientStop] = Field(min_length=2)
    opacity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    visible: Optional[bool] = None


class RadialGradientFill(BaseModel):
    type: Literal["GRADIENT_RADIAL"] = "GRADIENT_RADIAL"
    stops: list[GradientStop] = Field(min_length=2)
    opacity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    visible: Optional[bool] = None


class ImageFill(BaseModel):
    type: Literal["IMAGE"] = "IMAGE"
    assetId: str = Field(min_length=1)
    scaleMode: Optional[ImageScaleMode] = None
    opacity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    visible: Optional[bool] = None


Fill = Annotated[
    Union[SolidFill, LinearGradientFill, RadialGradientFill, ImageFill],
    Field(discriminator="type"),
]

StrokeAlign = Literal["INSIDE", "OUTSIDE", "CENTER"]


class Stroke(BaseModel):
    color: Color
    weight: float = Field(ge=0.0)
    align: StrokeAlign = "INSIDE"
    opacity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    dashPattern: Optional[list[Annotated[float, Field(ge=0.0)]]] = None
    visible: Optional[bool] = None


class ShadowOffset(BaseModel):
    x: float
    y: float


class DropShadowEffect(BaseModel):
    type: Literal["DROP_SHADOW"] = "DROP_SHADOW"
    color: Color
    offset: ShadowOffset
    radius: float = Field(ge=0.0)
    spread: Optional[float] = None
    visible: Optional[bool] = None


class InnerShadowEffect(BaseModel):
    type: Literal["INNER_SHADOW"] = "INNER_SHADOW"
    color: Color
    offset: ShadowOffset
    radius: float = Field(ge=0.0)
    spread: Optional[float] = None
    visible: Optional[bool] = None


class LayerBlurEffect(BaseModel):
    type: Literal["LAYER_BLUR"] = "LAYER_BLUR"
    radius: float = Field(ge=0.0)
    visible: Optional[bool] = None


class BackgroundBlurEffect(BaseModel):
    type: Literal["BACKGROUND_BLUR"] = "BACKGROUND_BLUR"
    radius: float = Field(ge=0.0)
    visible: Optional[bool] = None


Effect = Annotated[
    Union[
        DropShadowEffect,
        InnerShadowEffect,
        LayerBlurEffect,
        BackgroundBlurEffect,
    ],
    Field(discriminator="type"),
]

# ---------------------------------------------------------------------------
# Auto Layout & Node Base
# ---------------------------------------------------------------------------

LayoutMode = Literal["NONE", "HORIZONTAL", "VERTICAL"]
PrimaryAxisAlignItems = Literal["MIN", "CENTER", "MAX", "SPACE_BETWEEN"]
CounterAxisAlignItems = Literal["MIN", "CENTER", "MAX", "BASELINE"]
LayoutWrap = Literal["NO_WRAP", "WRAP"]
LayoutSizing = Literal["FIXED", "HUG", "FILL"]
LayoutPositioning = Literal["AUTO", "ABSOLUTE"]


class BaseNode(BaseModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    bounds: Bounds
    visible: bool = True
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)
    rotation: Optional[float] = None
    layoutPositioning: Optional[LayoutPositioning] = None
    layoutSizingHorizontal: Optional[LayoutSizing] = None
    layoutSizingVertical: Optional[LayoutSizing] = None
    fills: Optional[list[Fill]] = None
    strokes: Optional[list[Stroke]] = None
    effects: Optional[list[Effect]] = None


# ---------------------------------------------------------------------------
# Concrete IR Nodes
# ---------------------------------------------------------------------------

TextAlignHorizontal = Literal["LEFT", "CENTER", "RIGHT", "JUSTIFIED"]
TextAlignVertical = Literal["TOP", "CENTER", "BOTTOM"]
TextDecoration = Literal["NONE", "UNDERLINE", "STRIKETHROUGH"]
TextCase = Literal["ORIGINAL", "UPPER", "LOWER", "TITLE"]
TextAutoResize = Literal["NONE", "WIDTH_AND_HEIGHT", "HEIGHT", "TRUNCATE"]


class AutoLineHeight(BaseModel):
    unit: Literal["AUTO"] = "AUTO"


class SizedLineHeight(BaseModel):
    value: float = Field(gt=0.0)
    unit: Literal["PIXELS", "PERCENT"]


LineHeight = Union[
    Annotated[float, Field(gt=0.0)],
    AutoLineHeight,
    SizedLineHeight,
]


class TextStyleRange(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    color: Optional[Color] = None
    fontWeight: Optional[int] = Field(default=None, ge=100, le=900)


class TextNode(BaseNode):
    type: Literal["TEXT"] = "TEXT"
    characters: str
    fontFamily: str = Field(min_length=1)
    fontStyle: Optional[str] = Field(default=None, min_length=1)
    fontWeight: Optional[int] = Field(default=None, ge=100, le=900)
    fontSize: float = Field(gt=0.0)
    lineHeight: Optional[LineHeight] = None
    letterSpacing: Optional[float] = None
    textAlignHorizontal: Optional[TextAlignHorizontal] = None
    textAlignVertical: Optional[TextAlignVertical] = None
    textDecoration: Optional[TextDecoration] = None
    textCase: Optional[TextCase] = None
    textAutoResize: Optional[TextAutoResize] = None
    color: Optional[Color] = None
    styledRanges: Optional[list[TextStyleRange]] = None


class ImageNode(BaseNode):
    type: Literal["IMAGE"] = "IMAGE"
    assetId: str = Field(min_length=1)
    cropBox: Optional[Bounds] = None
    scaleMode: ImageScaleMode = "FILL"
    cornerRadius: Optional[CornerRadius] = None


class VectorNode(BaseNode):
    type: Literal["VECTOR"] = "VECTOR"
    iconLibrary: Optional[str] = Field(default=None, min_length=1)
    iconName: Optional[str] = Field(default=None, min_length=1)
    svgPath: Optional[str] = Field(default=None, min_length=1)
    viewBox: Optional[str] = Field(default=None, min_length=1)
    color: Optional[Color] = None

    @model_validator(mode="after")
    def validate_vector_source(self) -> VectorNode:
        has_svg = bool(self.svgPath)
        has_icon = bool(self.iconLibrary and self.iconName)
        if not (has_svg or has_icon):
            raise ValueError(
                "VectorNode must provide either svgPath or both iconLibrary and iconName"
            )
        return self


class FrameNode(BaseNode):
    type: Literal["FRAME"] = "FRAME"
    layoutMode: LayoutMode = "NONE"
    primaryAxisAlignItems: Optional[PrimaryAxisAlignItems] = None
    counterAxisAlignItems: Optional[CounterAxisAlignItems] = None
    itemSpacing: Optional[float] = Field(default=None, ge=0.0)
    counterAxisSpacing: Optional[float] = Field(default=None, ge=0.0)
    layoutWrap: Optional[LayoutWrap] = None
    padding: Optional[Padding] = None
    cornerRadius: Optional[CornerRadius] = None
    clipsContent: Optional[bool] = None
    children: list[IRNode] = Field(default_factory=list)


IRNode = Annotated[
    Union[FrameNode, TextNode, ImageNode, VectorNode],
    Field(discriminator="type"),
]

FrameNode.model_rebuild()

# ---------------------------------------------------------------------------
# Document & Assets
# ---------------------------------------------------------------------------


class Asset(BaseModel):
    id: Optional[str] = Field(default=None, min_length=1)
    type: Literal["IMAGE", "SVG", "FONT"] = "IMAGE"
    uri: str = Field(min_length=1)
    mimeType: Optional[str] = Field(default=None, min_length=1)
    width: Optional[float] = Field(default=None, gt=0.0)
    height: Optional[float] = Field(default=None, gt=0.0)


class Canvas(BaseModel):
    width: float = Field(gt=0.0)
    height: float = Field(gt=0.0)
    backgroundColor: Color
    scaleFactor: Optional[float] = Field(default=None, gt=0.0)


class DesignDocument(BaseModel):
    version: Literal["1.0"] = "1.0"
    canvas: Canvas
    assets: dict[str, Asset] = Field(default_factory=dict)
    root: FrameNode


# Export compiled regexes for convenience in tests/utilities
HEX_COLOR_RE = re.compile(HEX_COLOR_PATTERN)
RGBA_COLOR_RE = re.compile(RGBA_COLOR_PATTERN)
