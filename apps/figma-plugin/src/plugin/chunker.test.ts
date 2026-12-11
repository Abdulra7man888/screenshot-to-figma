import { describe, expect, it, vi } from "vitest";
import { DEFAULT_CHUNK_SIZE, processInChunks } from "./chunker";

describe("chunking utility", () => {
  it("processes items in chunks of 50 by default, yields between chunks, and reports progress", async () => {
    expect(DEFAULT_CHUNK_SIZE).toBe(50);

    const items = Array.from({ length: 125 }, (_, i) => i);
    const processedOrder: number[] = [];
    const progressEvents: Array<{
      processed: number;
      total: number;
      percent: number;
    }> = [];
    const yieldSpy = vi.fn(async () => {});

    await processInChunks(
      items,
      (item) => {
        processedOrder.push(item);
      },
      {
        yieldToEventLoop: yieldSpy,
        onProgress: (processed, total, percent) => {
          progressEvents.push({ processed, total, percent });
        },
      }
    );

    expect(processedOrder).toEqual(items);
    // 125 items / 50 per chunk = 3 chunks -> 2 yields between chunks
    expect(yieldSpy).toHaveBeenCalledTimes(2);
    expect(progressEvents).toEqual([
      { processed: 50, total: 125, percent: 40 },
      { processed: 100, total: 125, percent: 80 },
      { processed: 125, total: 125, percent: 100 },
    ]);
  });

  it("handles empty arrays without yielding and reports 100% progress", async () => {
    const yieldSpy = vi.fn(async () => {});
    const onProgress = vi.fn();

    await processInChunks([], () => {}, {
      yieldToEventLoop: yieldSpy,
      onProgress,
    });

    expect(yieldSpy).not.toHaveBeenCalled();
    expect(onProgress).toHaveBeenCalledWith(0, 0, 100);
  });

  it("supports custom chunk sizes", async () => {
    const items = ["a", "b", "c", "d", "e"];
    const yieldSpy = vi.fn(async () => {});
    const seen: string[] = [];

    await processInChunks(
      items,
      (item) => {
        seen.push(item);
      },
      { chunkSize: 2, yieldToEventLoop: yieldSpy }
    );

    expect(seen).toEqual(items);
    // 5 items / chunkSize 2 = 3 chunks -> 2 yields
    expect(yieldSpy).toHaveBeenCalledTimes(2);
  });
});
