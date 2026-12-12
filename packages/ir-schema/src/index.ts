import { z } from "zod";

// ---------------------------------------------------------------------------
// Primitives & Geometry
// ---------------------------------------------------------------------------

export const BoundsSchema = z.object({
  x: z.number(),
  y: z.number(),
  width: z.number().nonnegative(),
  height: z.number().nonnegative(),
});
export type Bounds = z.infer<typeof BoundsSchema>;

const HEX_COLOR_REGEX =
  /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;

const RGB_CHANNEL = "(?:25[0-5]|2[0-4]\\d|1?\\d?\\d)";
const ALPHA_CHANNEL = "(?:0|1|0?\\.\\d+|1\\.0+)";
const RGBA_COLOR_REGEX = new RegExp(
  `^(?:rgb\\(\\s*${RGB_CHANNEL}\\s*,\\s*${RGB_CHANNEL}\\s*,\\s*${RGB_CHANNEL}\\s*\\)|rgba\\(\\s*${RGB_CHANNEL}\\s*,\\s*${RGB_CHANNEL}\\s*,\\s*${RGB_CHANNEL}\\s*,\\s*${ALPHA_CHANNEL}\\s*\\))$`
);

export const HexColorSchema = z
  .string()
  .regex(HEX_COLOR_REGEX, "Invalid hex color");

export const RgbaStringColorSchema = z
  .string()
  .regex(RGBA_COLOR_REGEX, "Invalid rgb/rgba color string");

export const RgbaObjectColorSchema = z.object({
  r: z.number().min(0).max(1),
  g: z.number().min(0).max(1),
  b: z.number().min(0).max(1),
  a: z.number().min(0).max(1).default(1),
});
export type RgbaObjectColor = z.infer<typeof RgbaObjectColorSchema>;

export const ColorSchema = z.union([
  HexColorSchema,
  RgbaStringColorSchema,
  RgbaObjectColorSchema,
]);
export type Color = z.infer<typeof ColorSchema>;

export const PaddingSchema = z.object({
  top: z.number().nonnegative().default(0),
  right: z.number().nonnegative().default(0),
  bottom: z.number().nonnegative().default(0),
  left: z.number().nonnegative().default(0),
});
export type Padding = z.infer<typeof PaddingSchema>;

export const CornerRadiusSchema = z.union([
  z.number().nonnegative(),
  z.object({
    topLeft: z.number().nonnegative(),
    topRight: z.number().nonnegative(),
    bottomRight: z.number().nonnegative(),
    bottomLeft: z.number().nonnegative(),
  }),
]);
export type CornerRadius = z.infer<typeof CornerRadiusSchema>;

// ---------------------------------------------------------------------------
// Visual Styling: Fills, Strokes, Effects
// ---------------------------------------------------------------------------

export const ImageScaleModeSchema = z.enum(["FILL", "FIT", "CROP", "TILE"]);
export type ImageScaleMode = z.infer<typeof ImageScaleModeSchema>;

export const GradientStopSchema = z.object({
  position: z.number().min(0).max(1),
  color: ColorSchema,
});
export type GradientStop = z.infer<typeof GradientStopSchema>;

export const SolidFillSchema = z.object({
  type: z.literal("SOLID"),
  color: ColorSchema,
  opacity: z.number().min(0).max(1).optional(),
  visible: z.boolean().optional(),
});

export const LinearGradientFillSchema = z.object({
  type: z.literal("GRADIENT_LINEAR"),
  angle: z.number().optional(),
  stops: z.array(GradientStopSchema).min(2),
  opacity: z.number().min(0).max(1).optional(),
  visible: z.boolean().optional(),
});

export const RadialGradientFillSchema = z.object({
  type: z.literal("GRADIENT_RADIAL"),
  stops: z.array(GradientStopSchema).min(2),
  opacity: z.number().min(0).max(1).optional(),
  visible: z.boolean().optional(),
});

export const ImageFillSchema = z.object({
  type: z.literal("IMAGE"),
  assetId: z.string().min(1),
  scaleMode: ImageScaleModeSchema.optional(),
  opacity: z.number().min(0).max(1).optional(),
  visible: z.boolean().optional(),
});

export const FillSchema = z.discriminatedUnion("type", [
  SolidFillSchema,
  LinearGradientFillSchema,
  RadialGradientFillSchema,
  ImageFillSchema,
]);
export type Fill = z.infer<typeof FillSchema>;

export const StrokeAlignSchema = z.enum(["INSIDE", "OUTSIDE", "CENTER"]);
export type StrokeAlign = z.infer<typeof StrokeAlignSchema>;

export const StrokeSchema = z.object({
  color: ColorSchema,
  weight: z.number().nonnegative(),
  align: StrokeAlignSchema.default("INSIDE"),
  opacity: z.number().min(0).max(1).optional(),
  dashPattern: z.array(z.number().nonnegative()).optional(),
  visible: z.boolean().optional(),
});
export type Stroke = z.infer<typeof StrokeSchema>;

const ShadowOffsetSchema = z.object({
  x: z.number(),
  y: z.number(),
});

export const DropShadowEffectSchema = z.object({
  type: z.literal("DROP_SHADOW"),
  color: ColorSchema,
  offset: ShadowOffsetSchema,
  radius: z.number().nonnegative(),
  spread: z.number().optional(),
  visible: z.boolean().optional(),
});

export const InnerShadowEffectSchema = z.object({
  type: z.literal("INNER_SHADOW"),
  color: ColorSchema,
  offset: ShadowOffsetSchema,
  radius: z.number().nonnegative(),
  spread: z.number().optional(),
  visible: z.boolean().optional(),
});

export const LayerBlurEffectSchema = z.object({
  type: z.literal("LAYER_BLUR"),
  radius: z.number().nonnegative(),
  visible: z.boolean().optional(),
});

export const BackgroundBlurEffectSchema = z.object({
  type: z.literal("BACKGROUND_BLUR"),
  radius: z.number().nonnegative(),
  visible: z.boolean().optional(),
});

export const EffectSchema = z.discriminatedUnion("type", [
  DropShadowEffectSchema,
  InnerShadowEffectSchema,
  LayerBlurEffectSchema,
  BackgroundBlurEffectSchema,
]);
export type Effect = z.infer<typeof EffectSchema>;

// ---------------------------------------------------------------------------
// Auto Layout & Node Base
// ---------------------------------------------------------------------------

export const LayoutModeSchema = z.enum(["NONE", "HORIZONTAL", "VERTICAL"]);
export type LayoutMode = z.infer<typeof LayoutModeSchema>;

export const PrimaryAxisAlignItemsSchema = z.enum([
  "MIN",
  "CENTER",
  "MAX",
  "SPACE_BETWEEN",
]);
export type PrimaryAxisAlignItems = z.infer<typeof PrimaryAxisAlignItemsSchema>;

export const CounterAxisAlignItemsSchema = z.enum([
  "MIN",
  "CENTER",
  "MAX",
  "BASELINE",
]);
export type CounterAxisAlignItems = z.infer<typeof CounterAxisAlignItemsSchema>;

export const LayoutWrapSchema = z.enum(["NO_WRAP", "WRAP"]);
export type LayoutWrap = z.infer<typeof LayoutWrapSchema>;

export const LayoutSizingSchema = z.enum(["FIXED", "HUG", "FILL"]);
export type LayoutSizing = z.infer<typeof LayoutSizingSchema>;

export const LayoutPositioningSchema = z.enum(["AUTO", "ABSOLUTE"]);
export type LayoutPositioning = z.infer<typeof LayoutPositioningSchema>;

export const BaseNodeSchema = z.object({
  id: z.string().min(1),
  name: z.string().min(1),
  bounds: BoundsSchema,
  visible: z.boolean().default(true),
  opacity: z.number().min(0).max(1).default(1),
  rotation: z.number().optional(),
  layoutPositioning: LayoutPositioningSchema.optional(),
  layoutSizingHorizontal: LayoutSizingSchema.optional(),
  layoutSizingVertical: LayoutSizingSchema.optional(),
  fills: z.array(FillSchema).optional(),
  strokes: z.array(StrokeSchema).optional(),
  effects: z.array(EffectSchema).optional(),
});
export type BaseNode = z.infer<typeof BaseNodeSchema>;

// ---------------------------------------------------------------------------
// Concrete IR Nodes
// ---------------------------------------------------------------------------

export const TextAlignHorizontalSchema = z.enum([
  "LEFT",
  "CENTER",
  "RIGHT",
  "JUSTIFIED",
]);
export type TextAlignHorizontal = z.infer<typeof TextAlignHorizontalSchema>;

export const TextAlignVerticalSchema = z.enum(["TOP", "CENTER", "BOTTOM"]);
export type TextAlignVertical = z.infer<typeof TextAlignVerticalSchema>;

export const TextDecorationSchema = z.enum([
  "NONE",
  "UNDERLINE",
  "STRIKETHROUGH",
]);
export type TextDecoration = z.infer<typeof TextDecorationSchema>;

export const TextCaseSchema = z.enum(["ORIGINAL", "UPPER", "LOWER", "TITLE"]);
export type TextCase = z.infer<typeof TextCaseSchema>;

export const TextAutoResizeSchema = z.enum([
  "NONE",
  "WIDTH_AND_HEIGHT",
  "HEIGHT",
  "TRUNCATE",
]);
export type TextAutoResize = z.infer<typeof TextAutoResizeSchema>;

export const LineHeightSchema = z.union([
  z.number().positive(),
  z.object({
    unit: z.literal("AUTO"),
  }),
  z.object({
    value: z.number().positive(),
    unit: z.enum(["PIXELS", "PERCENT"]),
  }),
]);
export type LineHeight = z.infer<typeof LineHeightSchema>;

export const TextStyleRangeSchema = z.object({
  start: z.number().int().nonnegative(),
  end: z.number().int().positive(),
  color: ColorSchema.optional(),
  fontWeight: z.number().int().min(100).max(900).optional(),
});
export type TextStyleRange = z.infer<typeof TextStyleRangeSchema>;

export const TextNodeSchema = BaseNodeSchema.extend({
  type: z.literal("TEXT"),
  characters: z.string(),
  fontFamily: z.string().min(1),
  fontStyle: z.string().min(1).optional(),
  fontWeight: z.number().int().min(100).max(900).optional(),
  fontSize: z.number().positive(),
  lineHeight: LineHeightSchema.optional(),
  letterSpacing: z.number().optional(),
  textAlignHorizontal: TextAlignHorizontalSchema.optional(),
  textAlignVertical: TextAlignVerticalSchema.optional(),
  textDecoration: TextDecorationSchema.optional(),
  textCase: TextCaseSchema.optional(),
  textAutoResize: TextAutoResizeSchema.optional(),
  color: ColorSchema.optional(),
  styledRanges: z.array(TextStyleRangeSchema).optional(),
});
export type TextNode = z.infer<typeof TextNodeSchema>;

export const ImageNodeSchema = BaseNodeSchema.extend({
  type: z.literal("IMAGE"),
  assetId: z.string().min(1),
  cropBox: BoundsSchema.optional(),
  scaleMode: ImageScaleModeSchema.default("FILL"),
  cornerRadius: CornerRadiusSchema.optional(),
});
export type ImageNode = z.infer<typeof ImageNodeSchema>;

const VECTOR_SOURCE_ERROR =
  "VectorNode must provide either svgPath or both iconLibrary and iconName";

const hasVectorSource = (node: {
  svgPath?: string;
  iconLibrary?: string;
  iconName?: string;
}): boolean => Boolean(node.svgPath || (node.iconLibrary && node.iconName));

const BaseVectorNodeSchema = BaseNodeSchema.extend({
  type: z.literal("VECTOR"),
  iconLibrary: z.string().min(1).optional(),
  iconName: z.string().min(1).optional(),
  svgPath: z.string().min(1).optional(),
  viewBox: z.string().min(1).optional(),
  color: ColorSchema.optional(),
});

export const VectorNodeSchema = BaseVectorNodeSchema.refine(hasVectorSource, {
  message: VECTOR_SOURCE_ERROR,
});
export type VectorNode = z.infer<typeof VectorNodeSchema>;

const BaseFrameNodeSchema = BaseNodeSchema.extend({
  type: z.literal("FRAME"),
  layoutMode: LayoutModeSchema.default("NONE"),
  primaryAxisAlignItems: PrimaryAxisAlignItemsSchema.optional(),
  counterAxisAlignItems: CounterAxisAlignItemsSchema.optional(),
  itemSpacing: z.number().nonnegative().optional(),
  counterAxisSpacing: z.number().nonnegative().optional(),
  layoutWrap: LayoutWrapSchema.optional(),
  padding: PaddingSchema.optional(),
  cornerRadius: CornerRadiusSchema.optional(),
  clipsContent: z.boolean().optional(),
});

export type FrameNode = z.infer<typeof BaseFrameNodeSchema> & {
  children: IRNode[];
};

export type IRNode = FrameNode | TextNode | ImageNode | VectorNode;

export const FrameNodeSchema = BaseFrameNodeSchema.extend({
  children: z
    .lazy((): z.ZodType<IRNode[], z.ZodTypeDef, unknown> =>
      z.array(IRNodeSchema)
    )
    .default([]),
});

export const IRNodeSchema: z.ZodType<IRNode, z.ZodTypeDef, unknown> = z
  .discriminatedUnion("type", [
    FrameNodeSchema,
    TextNodeSchema,
    ImageNodeSchema,
    BaseVectorNodeSchema,
  ])
  .superRefine((node, ctx) => {
    if (node.type === "VECTOR" && !hasVectorSource(node)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: VECTOR_SOURCE_ERROR,
      });
    }
  });

// ---------------------------------------------------------------------------
// Document & Assets
// ---------------------------------------------------------------------------

export const AssetSchema = z.object({
  id: z.string().min(1).optional(),
  type: z.enum(["IMAGE", "SVG", "FONT"]).default("IMAGE"),
  uri: z.string().min(1),
  mimeType: z.string().min(1).optional(),
  width: z.number().positive().optional(),
  height: z.number().positive().optional(),
});
export type Asset = z.infer<typeof AssetSchema>;

export const CanvasSchema = z.object({
  width: z.number().positive(),
  height: z.number().positive(),
  backgroundColor: ColorSchema,
  scaleFactor: z.number().positive().optional(),
});
export type Canvas = z.infer<typeof CanvasSchema>;

export const DesignDocumentSchema = z.object({
  version: z.literal("1.0"),
  canvas: CanvasSchema,
  assets: z.record(z.string(), AssetSchema).default({}),
  root: FrameNodeSchema,
});
export type DesignDocument = z.infer<typeof DesignDocumentSchema>;
