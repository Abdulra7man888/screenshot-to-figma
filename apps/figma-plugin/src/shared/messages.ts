export interface RenderIRPayload {
  /** Raw IR document (validated via DesignDocumentSchema in the sandbox). */
  ir: unknown;
  /** Cropped PNG image buffers keyed by ImageNode id or assetId. */
  images: Record<string, Uint8Array>;
  /** Original uploaded screenshot PNG/JPG bytes for the locked reference layer. */
  referenceImage?: Uint8Array;
}

export type UIToPluginMessage =
  | { type: "RENDER_IR"; payload: RenderIRPayload }
  | { type: "CANCEL" };

export type PluginToUIMessage =
  | { type: "PROGRESS"; percent: number; stage: string }
  | { type: "COMPLETE"; nodeCount: number; durationMs: number }
  | { type: "ERROR"; message: string; details?: string[] };
