import type {
  DesignDocument,
  ImageNode as IRImageNode,
  IRNode,
} from "@snapfigma/ir-schema";

export interface LoadedImage {
  image: HTMLImageElement;
  width: number;
  height: number;
  bytes: Uint8Array;
}

export function collectImageNodes(root: IRNode): IRImageNode[] {
  const result: IRImageNode[] = [];
  const walk = (node: IRNode) => {
    if (node.type === "IMAGE") {
      result.push(node);
    } else if (node.type === "FRAME") {
      for (const child of node.children) {
        walk(child);
      }
    }
  };
  walk(root);
  return result;
}

export async function loadImageFile(file: File): Promise<LoadedImage> {
  const arrayBuffer = await file.arrayBuffer();
  const bytes = new Uint8Array(arrayBuffer);
  const url = URL.createObjectURL(file);

  try {
    const image = await new Promise<HTMLImageElement>((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error("Failed to decode image file."));
      img.src = url;
    });

    return {
      image,
      width: image.naturalWidth,
      height: image.naturalHeight,
      bytes,
    };
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function canvasToPngBytes(canvas: HTMLCanvasElement): Promise<Uint8Array> {
  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((result) => {
      if (result) resolve(result);
      else reject(new Error("Failed to encode cropped canvas to PNG."));
    }, "image/png");
  });
  return new Uint8Array(await blob.arrayBuffer());
}

/**
 * Crops every ImageNode's `cropBox` (or `bounds` fallback) from the uploaded
 * screenshot using an HTML5 Canvas and returns a map of node.id -> PNG Uint8Array.
 */
export async function cropImageNodesFromScreenshot(
  doc: DesignDocument,
  sourceImage: HTMLImageElement
): Promise<Record<string, Uint8Array>> {
  const imageNodes = collectImageNodes(doc.root);
  const cropped: Record<string, Uint8Array> = {};

  if (imageNodes.length === 0) return cropped;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("2D Canvas context is unavailable in this browser.");
  }

  for (const node of imageNodes) {
    const box = node.cropBox ?? node.bounds;
    const sx = Math.max(0, Math.min(sourceImage.naturalWidth - 1, box.x));
    const sy = Math.max(0, Math.min(sourceImage.naturalHeight - 1, box.y));
    const sw = Math.max(
      1,
      Math.min(sourceImage.naturalWidth - sx, Math.round(box.width))
    );
    const sh = Math.max(
      1,
      Math.min(sourceImage.naturalHeight - sy, Math.round(box.height))
    );

    canvas.width = sw;
    canvas.height = sh;
    ctx.clearRect(0, 0, sw, sh);
    ctx.drawImage(sourceImage, sx, sy, sw, sh, 0, 0, sw, sh);

    cropped[node.id] = await canvasToPngBytes(canvas);
  }

  return cropped;
}

/**
 * Generates clean gradient PNG placeholder buffers for ImageNodes when running
 * "Load Mock IR" without an uploaded screenshot.
 */
export async function generatePlaceholderImages(
  doc: DesignDocument
): Promise<Record<string, Uint8Array>> {
  const imageNodes = collectImageNodes(doc.root);
  const placeholders: Record<string, Uint8Array> = {};

  if (imageNodes.length === 0) return placeholders;

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) return placeholders;

  for (const node of imageNodes) {
    const w = Math.max(1, Math.round(node.bounds.width || 128));
    const h = Math.max(1, Math.round(node.bounds.height || 128));
    canvas.width = w;
    canvas.height = h;

    const grad = ctx.createLinearGradient(0, 0, w, h);
    grad.addColorStop(0, "#6366F1");
    grad.addColorStop(1, "#0EA5E9");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    placeholders[node.id] = await canvasToPngBytes(canvas);
  }

  return placeholders;
}
