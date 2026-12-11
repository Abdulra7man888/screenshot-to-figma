export const DEFAULT_CHUNK_SIZE = 50;

export interface ChunkOptions {
  chunkSize?: number;
  yieldToEventLoop?: () => Promise<void>;
  onProgress?: (processed: number, total: number, percent: number) => void;
}

export function defaultYield(): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
}

/**
 * Processes items in fixed-size chunks (default 50), yielding to the event loop
 * between chunks so the Figma main thread stays responsive.
 */
export async function processInChunks<T>(
  items: readonly T[],
  handler: (item: T, index: number) => void | Promise<void>,
  options: ChunkOptions = {}
): Promise<void> {
  const chunkSize = Math.max(1, Math.floor(options.chunkSize ?? DEFAULT_CHUNK_SIZE));
  const yieldFn = options.yieldToEventLoop ?? defaultYield;
  const total = items.length;

  if (total === 0) {
    options.onProgress?.(0, 0, 100);
    return;
  }

  for (let start = 0; start < total; start += chunkSize) {
    const end = Math.min(start + chunkSize, total);
    for (let i = start; i < end; i++) {
      await handler(items[i], i);
    }

    const percent = Math.round((end / total) * 100);
    options.onProgress?.(end, total, percent);

    if (end < total) {
      await yieldFn();
    }
  }
}
