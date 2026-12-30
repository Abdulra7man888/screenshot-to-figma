export interface RenderIRPayload {
  /** Raw IR document (validated via DesignDocumentSchema in the sandbox). */
  ir: unknown;
  /** Cropped PNG image buffers keyed by ImageNode id or assetId. */
  images: Record<string, Uint8Array>;
  /** Original uploaded screenshot PNG/JPG bytes for the locked reference layer. */
  referenceImage?: Uint8Array;
}

export interface BatchRenderItem extends RenderIRPayload {
  /** Optional display label (e.g. screenshot stem or filename). */
  name?: string;
}

export interface RenderBatchPayload {
  items: BatchRenderItem[];
  /** Number of items per grid row (default: 3). */
  columns?: number;
  /** Horizontal gap between grid cells in px (default: 160). */
  gapX?: number;
  /** Vertical gap between grid rows in px (default: 160). */
  gapY?: number;
}

export type UIToPluginMessage =
  | { type: "RENDER_IR"; payload: RenderIRPayload }
  | { type: "RENDER_BATCH"; payload: RenderBatchPayload }
  | { type: "CANCEL" };

export type PluginToUIMessage =
  | { type: "PROGRESS"; percent: number; stage: string }
  | { type: "COMPLETE"; nodeCount: number; durationMs: number }
  | { type: "ERROR"; message: string; details?: string[] };
