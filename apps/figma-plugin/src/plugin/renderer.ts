import {
  DesignDocumentSchema,
  type Bounds,
  type CornerRadius,
  type DesignDocument,
  type Effect as IREffect,
  type Fill as IRFill,
  type FrameNode as IRFrameNode,
  type ImageNode as IRImageNode,
  type IRNode,
  type Stroke as IRStroke,
  type TextNode as IRTextNode,
  type VectorNode as IRVectorNode,
} from "@snapfigma/ir-schema";
import type {
  PluginToUIMessage,
  RenderBatchPayload,
  RenderIRPayload,
} from "../shared/messages";
import { DEFAULT_CHUNK_SIZE, processInChunks } from "./chunker";
import { colorToHex, parseColorToFigma } from "./color";
import {
  collectUniqueFonts,
  DEFAULT_FALLBACK_FAMILY,
  fontKey,
  getTextNodeFont,
  preloadFonts,
  type FontDescriptor,
} from "./fonts";

type PostMessageFn = (msg: PluginToUIMessage) => void;

interface RenderTask {
  node: IRNode;
  parentId: string | null;
  isRoot: boolean;
}

function createLinearGradientTransform(angleDeg = 0): Transform {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  const cos = Math.cos(rad);
  const sin = Math.sin(rad);
  return [
    [cos, sin, 0.5 - 0.5 * cos - 0.5 * sin],
    [-sin, cos, 0.5 + 0.5 * sin - 0.5 * cos],
  ];
}

function convertFills(
  fills: readonly IRFill[],
  images: Record<string, Uint8Array>,
  imageHashCache: Map<string, string>
): Paint[] {
  const result: Paint[] = [];

  for (const fill of fills) {
    if (fill.type === "SOLID") {
      const parsed = parseColorToFigma(fill.color, fill.opacity);
      result.push({
        type: "SOLID",
        color: parsed.rgb,
        opacity: parsed.opacity,
        visible: fill.visible ?? true,
      });
    } else if (fill.type === "GRADIENT_LINEAR") {
      result.push({
        type: "GRADIENT_LINEAR",
        gradientTransform: createLinearGradientTransform(fill.angle ?? 0),
        gradientStops: fill.stops.map((stop) => ({
          position: stop.position,
          color: parseColorToFigma(stop.color).rgba,
        })),
        opacity: fill.opacity ?? 1,
        visible: fill.visible ?? true,
      });
    } else if (fill.type === "GRADIENT_RADIAL") {
      result.push({
        type: "GRADIENT_RADIAL",
        gradientTransform: [
          [1, 0, 0],
          [0, 1, 0],
        ],
        gradientStops: fill.stops.map((stop) => ({
          position: stop.position,
          color: parseColorToFigma(stop.color).rgba,
        })),
        opacity: fill.opacity ?? 1,
        visible: fill.visible ?? true,
      });
    } else if (fill.type === "IMAGE") {
      const hash = getOrCreateImageHash(fill.assetId, images, imageHashCache);
      if (hash) {
        result.push({
          type: "IMAGE",
          imageHash: hash,
          scaleMode: fill.scaleMode ?? "FILL",
          opacity: fill.opacity ?? 1,
          visible: fill.visible ?? true,
        });
      }
    }
  }

  return result;
}

function convertStrokes(strokes: readonly IRStroke[]): {
  paints: Paint[];
  weight: number;
  align: "INSIDE" | "OUTSIDE" | "CENTER";
  dashPattern?: number[];
} {
  const first = strokes[0];
  const paints: Paint[] = strokes.map((stroke) => {
    const parsed = parseColorToFigma(stroke.color, stroke.opacity);
    return {
      type: "SOLID",
      color: parsed.rgb,
      opacity: parsed.opacity,
      visible: stroke.visible ?? true,
    };
  });

  return {
    paints,
    weight: first?.weight ?? 0,
    align: first?.align ?? "INSIDE",
    dashPattern: first?.dashPattern,
  };
}

function convertEffects(effects: readonly IREffect[]): Effect[] {
  return effects.map((effect): Effect => {
    if (effect.type === "DROP_SHADOW" || effect.type === "INNER_SHADOW") {
      return {
        type: effect.type,
        color: parseColorToFigma(effect.color).rgba,
        offset: effect.offset,
        radius: effect.radius,
        spread: effect.spread ?? 0,
        visible: effect.visible ?? true,
        blendMode: "NORMAL",
      };
    }
    return {
      type: effect.type,
      blurType: "NORMAL",
      radius: effect.radius,
      visible: effect.visible ?? true,
    };
  });
}

function applyCornerRadius(
  target: FrameNode | RectangleNode,
  cornerRadius?: CornerRadius
): void {
  if (cornerRadius === undefined) return;
  if (typeof cornerRadius === "number") {
    target.cornerRadius = cornerRadius;
  } else {
    target.topLeftRadius = cornerRadius.topLeft;
    target.topRightRadius = cornerRadius.topRight;
    target.bottomRightRadius = cornerRadius.bottomRight;
    target.bottomLeftRadius = cornerRadius.bottomLeft;
  }
}

function getOrCreateImageHash(
  key: string,
  images: Record<string, Uint8Array>,
  cache: Map<string, string>
): string | null {
  const cached = cache.get(key);
  if (cached) return cached;

  const bytes = images[key];
  if (!bytes || bytes.length === 0) return null;

  const image = figma.createImage(bytes);
  cache.set(key, image.hash);
  return image.hash;
}

function escapeXmlAttr(value: string): string {
  return value
    .replace(/&/g, "&amp;")
    .replace(/"/g, "&quot;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function buildSvgMarkup(node: IRVectorNode): string {
  const width = Math.max(1, Math.round(node.bounds.width || 24));
  const height = Math.max(1, Math.round(node.bounds.height || 24));
  const fillHex = node.color
    ? colorToHex(node.color)
    : node.fills?.[0]?.type === "SOLID"
      ? colorToHex(node.fills[0].color)
      : "#0F172A";

  if (node.svgPath) {
    const trimmed = node.svgPath.trim();
    if (trimmed.toLowerCase().startsWith("<svg")) {
      return trimmed;
    }
    const viewBox = escapeXmlAttr(node.viewBox ?? `0 0 ${width} ${height}`);
    const d = escapeXmlAttr(trimmed);
    return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="${viewBox}"><path d="${d}" fill="${fillHex}" /></svg>`;
  }

  // Fallback geometric vector when only iconLibrary + iconName are supplied
  const viewBox = escapeXmlAttr(node.viewBox ?? "0 0 24 24");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="${viewBox}"><rect x="3" y="3" width="18" height="18" rx="4" fill="none" stroke="${fillHex}" stroke-width="2" /></svg>`;
}

function flattenTree(root: IRFrameNode): RenderTask[] {
  const tasks: RenderTask[] = [];
  const walk = (node: IRNode, parentId: string | null, isRoot: boolean) => {
    tasks.push({ node, parentId, isRoot });
    if (node.type === "FRAME") {
      for (const child of node.children) {
        walk(child, node.id, false);
      }
    }
  };
  walk(root, null, true);
  return tasks;
}

function applyCommonGeometry(sceneNode: SceneNode, node: IRNode): void {
  sceneNode.name = node.name;
  sceneNode.visible = node.visible;
  if ("opacity" in sceneNode) {
    sceneNode.opacity = node.opacity;
  }
  if ("x" in sceneNode && "y" in sceneNode) {
    sceneNode.x = node.bounds.x;
    sceneNode.y = node.bounds.y;
  }
  if ("rotation" in sceneNode && node.rotation !== undefined) {
    sceneNode.rotation = node.rotation;
  }
}

function applyChildLayoutProps(
  sceneNode: SceneNode,
  node: IRNode,
  parentFrame: FrameNode | null
): void {
  if (!parentFrame || parentFrame.layoutMode === "NONE") return;

  if ("layoutPositioning" in sceneNode && node.layoutPositioning) {
    sceneNode.layoutPositioning = node.layoutPositioning;
  }
  if (
    "layoutSizingHorizontal" in sceneNode &&
    node.layoutSizingHorizontal &&
    sceneNode.layoutPositioning !== "ABSOLUTE"
  ) {
    try {
      sceneNode.layoutSizingHorizontal = node.layoutSizingHorizontal;
    } catch {
      // Ignore invalid sizing combinations on non-auto-layout children
    }
  }
  if (
    "layoutSizingVertical" in sceneNode &&
    node.layoutSizingVertical &&
    sceneNode.layoutPositioning !== "ABSOLUTE"
  ) {
    try {
      sceneNode.layoutSizingVertical = node.layoutSizingVertical;
    } catch {
      // Ignore invalid sizing combinations on non-auto-layout children
    }
  }
}

function createFrameNode(
  node: IRFrameNode,
  isRoot: boolean,
  doc: DesignDocument,
  images: Record<string, Uint8Array>,
  imageHashCache: Map<string, string>
): FrameNode {
  const frame = figma.createFrame();
  applyCommonGeometry(frame, node);

  const targetWidth = Math.max(
    1,
    node.bounds.width || (isRoot ? doc.canvas.width : 1)
  );
  const targetHeight = Math.max(
    1,
    node.bounds.height || (isRoot ? doc.canvas.height : 1)
  );

  // Set layoutMode BEFORE resize() and lock both axes to FIXED so Figma does
  // not collapse SPACE_BETWEEN headers or auto-layout cards down to HUG.
  frame.layoutMode = node.layoutMode;
  if (node.layoutMode !== "NONE") {
    frame.primaryAxisSizingMode = "FIXED";
    frame.counterAxisSizingMode = "FIXED";
    if (node.primaryAxisAlignItems) {
      frame.primaryAxisAlignItems = node.primaryAxisAlignItems;
    }
    if (node.counterAxisAlignItems) {
      frame.counterAxisAlignItems = node.counterAxisAlignItems;
    }
    if (node.itemSpacing !== undefined) {
      frame.itemSpacing = node.itemSpacing;
    }
    if (node.layoutWrap) {
      frame.layoutWrap = node.layoutWrap;
      if (node.layoutWrap === "WRAP" && node.counterAxisSpacing !== undefined) {
        frame.counterAxisSpacing = node.counterAxisSpacing;
      }
    }
    if (node.padding) {
      frame.paddingTop = node.padding.top;
      frame.paddingRight = node.padding.right;
      frame.paddingBottom = node.padding.bottom;
      frame.paddingLeft = node.padding.left;
    }
  }

  frame.resize(targetWidth, targetHeight);

  applyCornerRadius(frame, node.cornerRadius);
  frame.clipsContent = node.clipsContent ?? isRoot;

  if (node.fills && node.fills.length > 0) {
    frame.fills = convertFills(node.fills, images, imageHashCache);
  } else if (isRoot) {
    const bg = parseColorToFigma(doc.canvas.backgroundColor);
    frame.fills = [{ type: "SOLID", color: bg.rgb, opacity: bg.opacity }];
  } else {
    frame.fills = [];
  }

  if (node.strokes && node.strokes.length > 0) {
    const { paints, weight, align, dashPattern } = convertStrokes(node.strokes);
    frame.strokes = paints;
    frame.strokeWeight = weight;
    frame.strokeAlign = align;
    if (dashPattern) frame.dashPattern = dashPattern;
  }

  if (node.effects && node.effects.length > 0) {
    frame.effects = convertEffects(node.effects);
  }

  return frame;
}

function createTextNode(
  node: IRTextNode,
  fontMap: Map<string, FontDescriptor>,
  images: Record<string, Uint8Array>,
  imageHashCache: Map<string, string>
): TextNode {
  const text = figma.createText();
  applyCommonGeometry(text, node);

  const requestedFont = getTextNodeFont(node);
  const resolvedFont = fontMap.get(fontKey(requestedFont)) ?? {
    family: DEFAULT_FALLBACK_FAMILY,
    style: "Regular",
  };
  text.fontName = resolvedFont;
  text.characters = node.characters;
  text.fontSize = node.fontSize;

  if (node.lineHeight !== undefined) {
    if (typeof node.lineHeight === "number") {
      text.lineHeight = { value: node.lineHeight, unit: "PIXELS" };
    } else if (node.lineHeight.unit === "AUTO") {
      text.lineHeight = { unit: "AUTO" };
    } else {
      text.lineHeight = {
        value: node.lineHeight.value,
        unit: node.lineHeight.unit,
      };
    }
  }

  if (node.letterSpacing !== undefined) {
    text.letterSpacing = { value: node.letterSpacing, unit: "PIXELS" };
  }
  if (node.textAlignHorizontal) {
    text.textAlignHorizontal = node.textAlignHorizontal;
  }
  if (node.textAlignVertical) {
    text.textAlignVertical = node.textAlignVertical;
  }
  if (node.textDecoration) {
    text.textDecoration = node.textDecoration;
  }
  if (node.textCase) {
    text.textCase = node.textCase;
  }
  if (node.textAutoResize) {
    text.textAutoResize = node.textAutoResize;
  }

  // Respect fills over color shorthand
  if (node.fills && node.fills.length > 0) {
    text.fills = convertFills(node.fills, images, imageHashCache);
  } else if (node.color !== undefined) {
    const parsed = parseColorToFigma(node.color);
    text.fills = [
      { type: "SOLID", color: parsed.rgb, opacity: parsed.opacity },
    ];
  }

  // Apply mixed-color / mixed-weight inline text ranges (e.g. "$1,027 / $1,200"
  // or "Nov: $118,200 (+12.4%)") using Figma's range styling API.
  if (node.styledRanges && node.styledRanges.length > 0 && text.characters.length > 0) {
    const maxLen = text.characters.length;
    for (const range of node.styledRanges) {
      const start = Math.max(0, Math.min(maxLen, range.start));
      const end = Math.max(start, Math.min(maxLen, range.end));
      if (end <= start) continue;
      if (range.color !== undefined && typeof text.setRangeFills === "function") {
        const parsed = parseColorToFigma(range.color);
        text.setRangeFills(start, end, [
          { type: "SOLID", color: parsed.rgb, opacity: parsed.opacity },
        ]);
      }
    }
  }

  if (node.strokes && node.strokes.length > 0) {
    const { paints, weight, align } = convertStrokes(node.strokes);
    text.strokes = paints;
    text.strokeWeight = weight;
    text.strokeAlign = align;
  }

  if (node.effects && node.effects.length > 0) {
    text.effects = convertEffects(node.effects);
  }

  if (node.textAutoResize === "WIDTH_AND_HEIGHT") {
    // Do not force fixed dimensions; let Figma hug the single-line text.
  } else if (node.textAutoResize === "HEIGHT") {
    if (node.bounds.width > 0) {
      text.resize(node.bounds.width, text.height);
    }
  } else if (node.bounds.width > 0 && node.bounds.height > 0) {
    text.resize(node.bounds.width, node.bounds.height);
  }

  return text;
}

function createImageNode(
  node: IRImageNode,
  images: Record<string, Uint8Array>,
  imageHashCache: Map<string, string>
): RectangleNode {
  const rect = figma.createRectangle();
  applyCommonGeometry(rect, node);
  rect.resize(Math.max(1, node.bounds.width), Math.max(1, node.bounds.height));
  applyCornerRadius(rect, node.cornerRadius);

  const hash =
    getOrCreateImageHash(node.id, images, imageHashCache) ??
    getOrCreateImageHash(node.assetId, images, imageHashCache);

  if (hash) {
    rect.fills = [
      {
        type: "IMAGE",
        imageHash: hash,
        scaleMode: node.scaleMode === "CROP" ? "FILL" : node.scaleMode,
      },
    ];
  } else if (node.fills && node.fills.length > 0) {
    rect.fills = convertFills(node.fills, images, imageHashCache);
  } else {
    rect.fills = [{ type: "SOLID", color: { r: 0.89, g: 0.91, b: 0.94 } }];
  }

  if (node.strokes && node.strokes.length > 0) {
    const { paints, weight, align, dashPattern } = convertStrokes(node.strokes);
    rect.strokes = paints;
    rect.strokeWeight = weight;
    rect.strokeAlign = align;
    if (dashPattern) rect.dashPattern = dashPattern;
  }

  if (node.effects && node.effects.length > 0) {
    rect.effects = convertEffects(node.effects);
  }

  return rect;
}

function createVectorPlaceholder(node: IRVectorNode): FrameNode {
  const placeholder = figma.createFrame();
  applyCommonGeometry(placeholder, node);
  placeholder.resize(
    Math.max(1, node.bounds.width || 24),
    Math.max(1, node.bounds.height || 24)
  );
  placeholder.cornerRadius = 4;
  placeholder.fills = [{ type: "SOLID", color: { r: 0.94, g: 0.95, b: 0.97 } }];
  placeholder.strokes = [
    { type: "SOLID", color: { r: 0.79, g: 0.83, b: 0.88 } },
  ];
  placeholder.strokeWeight = 1;
  placeholder.strokeAlign = "INSIDE";
  return placeholder;
}

function createVectorNode(node: IRVectorNode): FrameNode {
  const svgMarkup = buildSvgMarkup(node);
  let vectorFrame: FrameNode;
  try {
    vectorFrame = figma.createNodeFromSvg(svgMarkup);
  } catch {
    vectorFrame = createVectorPlaceholder(node);
  }

  applyCommonGeometry(vectorFrame, node);

  if (node.bounds.width > 0 && node.bounds.height > 0) {
    vectorFrame.resize(node.bounds.width, node.bounds.height);
  }

  if (node.effects && node.effects.length > 0) {
    vectorFrame.effects = convertEffects(node.effects);
  }

  return vectorFrame;
}

function placeReferenceLayer(
  referenceImage: Uint8Array,
  doc: DesignDocument,
  offsetX = 0,
  offsetY = 0,
  label?: string
): RectangleNode {
  const refRect = figma.createRectangle();
  refRect.name = label
    ? `${label} — Reference Screenshot (Locked)`
    : "Reference Screenshot (Locked)";
  refRect.x = doc.root.bounds.x + offsetX;
  refRect.y = doc.root.bounds.y + offsetY;
  refRect.resize(doc.canvas.width, doc.canvas.height);

  const image = figma.createImage(referenceImage);
  refRect.fills = [
    {
      type: "IMAGE",
      imageHash: image.hash,
      scaleMode: "FILL",
    },
  ];
  refRect.locked = true;
  figma.currentPage.appendChild(refRect);
  return refRect;
}

export async function renderDesignDocument(
  payload: RenderIRPayload,
  postMessage: PostMessageFn
): Promise<void> {
  const startedAt = Date.now();
  postMessage({ type: "PROGRESS", percent: 5, stage: "Validating IR schema..." });

  const validation = DesignDocumentSchema.safeParse(payload.ir);
  if (!validation.success) {
    const details = validation.error.issues.map(
      (issue) => `${issue.path.join(".") || "root"}: ${issue.message}`
    );
    postMessage({
      type: "ERROR",
      message: "Invalid IR v1 DesignDocument",
      details,
    });
    return;
  }

  const doc = validation.data;
  const images = payload.images ?? {};
  const imageHashCache = new Map<string, string>();

  try {
    postMessage({ type: "PROGRESS", percent: 10, stage: "Preloading fonts..." });
    const uniqueFonts = collectUniqueFonts(doc.root);
    const fontMap = await preloadFonts(
      uniqueFonts,
      (font) => figma.loadFontAsync(font),
      6
    );

    postMessage({
      type: "PROGRESS",
      percent: 20,
      stage: "Preparing canvas & reference layer...",
    });

    if (payload.referenceImage && payload.referenceImage.length > 0) {
      placeReferenceLayer(
        payload.referenceImage,
        doc,
        -(doc.canvas.width + 48),
        0
      );
    }

    const tasks = flattenTree(doc.root);
    const frameRegistry = new Map<string, FrameNode>();
    const boundsRegistry = new Map<string, Bounds>();
    let rootFrame: FrameNode | null = null;

    await processInChunks(
      tasks,
      (task) => {
        const parentFrame = task.parentId
          ? (frameRegistry.get(task.parentId) ?? null)
          : null;

        let created: SceneNode;
        if (task.node.type === "FRAME") {
          const frame = createFrameNode(
            task.node,
            task.isRoot,
            doc,
            images,
            imageHashCache
          );
          frameRegistry.set(task.node.id, frame);
          boundsRegistry.set(task.node.id, task.node.bounds);
          if (task.isRoot) {
            rootFrame = frame;
          }
          created = frame;
        } else if (task.node.type === "TEXT") {
          created = createTextNode(task.node, fontMap, images, imageHashCache);
        } else if (task.node.type === "IMAGE") {
          created = createImageNode(task.node, images, imageHashCache);
        } else {
          created = createVectorNode(task.node);
        }

        if (parentFrame) {
          parentFrame.appendChild(created);
          const parentBounds = task.parentId
            ? boundsRegistry.get(task.parentId)
            : undefined;
          applyChildLayoutProps(created, task.node, parentFrame);
          const usesRelativeCoords =
            parentFrame.layoutMode === "NONE" ||
            task.node.layoutPositioning === "ABSOLUTE";
          if (usesRelativeCoords && parentBounds && "x" in created && "y" in created) {
            created.x = task.node.bounds.x - parentBounds.x;
            created.y = task.node.bounds.y - parentBounds.y;
          }
        } else {
          figma.currentPage.appendChild(created);
        }
      },
      {
        chunkSize: DEFAULT_CHUNK_SIZE,
        onProgress: (processed, total, chunkPercent) => {
          const overall = 20 + Math.round((chunkPercent / 100) * 78);
          postMessage({
            type: "PROGRESS",
            percent: Math.min(98, overall),
            stage: `Rendering nodes (${processed}/${total})...`,
          });
        },
      }
    );

    if (rootFrame) {
      figma.currentPage.selection = [rootFrame];
      figma.viewport.scrollAndZoomIntoView([rootFrame]);
    }

    postMessage({ type: "PROGRESS", percent: 100, stage: "Done" });
    postMessage({
      type: "COMPLETE",
      nodeCount: tasks.length,
      durationMs: Date.now() - startedAt,
    });
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : "Unexpected Figma rendering error";
    postMessage({
      type: "ERROR",
      message: `Failed to render design: ${message}`,
    });
  }
}

export async function renderBatchDesignDocuments(
  payload: RenderBatchPayload,
  postMessage: PostMessageFn
): Promise<void> {
  const startedAt = Date.now();
  const items = payload.items ?? [];
  if (items.length === 0) {
    postMessage({
      type: "ERROR",
      message: "Batch payload contains no IR documents.",
    });
    return;
  }

  const columns = Math.max(1, Math.floor(payload.columns ?? 3));
  const gapX = Math.max(0, payload.gapX ?? 160);
  const gapY = Math.max(0, payload.gapY ?? 160);
  const refGap = 40;

  postMessage({
    type: "PROGRESS",
    percent: 5,
    stage: `Validating ${items.length} batch IR documents...`,
  });

  const validated: Array<{
    name: string;
    doc: DesignDocument;
    images: Record<string, Uint8Array>;
    referenceImage?: Uint8Array;
  }> = [];
  const validationErrors: string[] = [];

  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    const parsed = DesignDocumentSchema.safeParse(item.ir);
    const label = item.name || `Screen ${i + 1}`;
    if (!parsed.success) {
      const firstIssue = parsed.error.issues[0];
      validationErrors.push(
        `${label}: ${firstIssue?.path.join(".") || "root"} ${firstIssue?.message ?? "Invalid IR"}`
      );
      continue;
    }
    validated.push({
      name: label,
      doc: parsed.data,
      images: item.images ?? {},
      referenceImage: item.referenceImage,
    });
  }

  if (validated.length === 0) {
    postMessage({
      type: "ERROR",
      message: "No valid IR v1 documents found in batch.",
      details: validationErrors,
    });
    return;
  }

  try {
    postMessage({
      type: "PROGRESS",
      percent: 10,
      stage: "Preloading fonts across batch...",
    });
    const allFontsMap = new Map<string, FontDescriptor>();
    for (const entry of validated) {
      for (const font of collectUniqueFonts(entry.doc.root)) {
        allFontsMap.set(fontKey(font), font);
      }
    }
    const fontMap = await preloadFonts(
      Array.from(allFontsMap.values()),
      (font) => figma.loadFontAsync(font),
      6
    );

    const createdRoots: SceneNode[] = [];
    let totalNodes = 0;
    let cursorX = 0;
    let cursorY = 0;
    let rowMaxHeight = 0;

    for (let idx = 0; idx < validated.length; idx++) {
      const entry = validated[idx];
      const { doc, images, referenceImage, name } = entry;
      const col = idx % columns;
      if (col === 0 && idx > 0) {
        cursorX = 0;
        cursorY += rowMaxHeight + gapY;
        rowMaxHeight = 0;
      }

      const hasRef = Boolean(referenceImage && referenceImage.length > 0);
      const canvasOffsetX = hasRef ? cursorX + doc.canvas.width + refGap : cursorX;
      const canvasOffsetY = cursorY;

      if (hasRef && referenceImage) {
        placeReferenceLayer(referenceImage, doc, cursorX, cursorY, name);
      }

      const imageHashCache = new Map<string, string>();
      const tasks = flattenTree(doc.root);
      const frameRegistry = new Map<string, FrameNode>();
      const boundsRegistry = new Map<string, Bounds>();
      let rootFrame: FrameNode | null = null;

      await processInChunks(
        tasks,
        (task) => {
          const parentFrame = task.parentId
            ? (frameRegistry.get(task.parentId) ?? null)
            : null;

          let created: SceneNode;
          if (task.node.type === "FRAME") {
            const frame = createFrameNode(
              task.node,
              task.isRoot,
              doc,
              images,
              imageHashCache
            );
            if (task.isRoot) {
              frame.name = `${name} — ${frame.name}`;
              frame.x = canvasOffsetX;
              frame.y = canvasOffsetY;
              rootFrame = frame;
            }
            frameRegistry.set(task.node.id, frame);
            boundsRegistry.set(task.node.id, task.node.bounds);
            created = frame;
          } else if (task.node.type === "TEXT") {
            created = createTextNode(task.node, fontMap, images, imageHashCache);
          } else if (task.node.type === "IMAGE") {
            created = createImageNode(task.node, images, imageHashCache);
          } else {
            created = createVectorNode(task.node);
          }

          if (parentFrame) {
            parentFrame.appendChild(created);
            const parentBounds = task.parentId
              ? boundsRegistry.get(task.parentId)
              : undefined;
            applyChildLayoutProps(created, task.node, parentFrame);
            const usesRelativeCoords =
              parentFrame.layoutMode === "NONE" ||
              task.node.layoutPositioning === "ABSOLUTE";
            if (
              usesRelativeCoords &&
              parentBounds &&
              "x" in created &&
              "y" in created
            ) {
              created.x = task.node.bounds.x - parentBounds.x;
              created.y = task.node.bounds.y - parentBounds.y;
            }
          } else {
            figma.currentPage.appendChild(created);
          }
        },
        { chunkSize: DEFAULT_CHUNK_SIZE }
      );

      totalNodes += tasks.length;
      if (rootFrame) {
        createdRoots.push(rootFrame);
      }

      const cellWidth = hasRef
        ? doc.canvas.width * 2 + refGap
        : doc.canvas.width;
      cursorX += cellWidth + gapX;
      rowMaxHeight = Math.max(rowMaxHeight, doc.canvas.height);

      const percent = 15 + Math.round(((idx + 1) / validated.length) * 83);
      postMessage({
        type: "PROGRESS",
        percent: Math.min(98, percent),
        stage: `Imported ${idx + 1}/${validated.length}: ${name}`,
      });
    }

    if (createdRoots.length > 0) {
      figma.currentPage.selection = createdRoots;
      figma.viewport.scrollAndZoomIntoView(createdRoots);
    }

    postMessage({ type: "PROGRESS", percent: 100, stage: "Batch import complete" });
    postMessage({
      type: "COMPLETE",
      nodeCount: totalNodes,
      durationMs: Date.now() - startedAt,
    });
  } catch (error) {
    const message =
      error instanceof Error
        ? error.message
        : "Unexpected Figma batch rendering error";
    postMessage({
      type: "ERROR",
      message: `Failed to render batch: ${message}`,
    });
  }
}
