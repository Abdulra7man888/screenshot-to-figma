import { describe, expect, it } from "vitest";
import type { FrameNode as IRFrameNode } from "@snapfigma/ir-schema";
import {
  collectUniqueFonts,
  fontKey,
  preloadFonts,
  resolveFontFallbackChain,
  weightToFontStyle,
  type FontDescriptor,
} from "./fonts";

describe("font fallback resolver & preloader", () => {
  it("maps numeric font weights to standard Figma font styles", () => {
    expect(weightToFontStyle(undefined)).toBe("Regular");
    expect(weightToFontStyle(300)).toBe("Light");
    expect(weightToFontStyle(400)).toBe("Regular");
    expect(weightToFontStyle(500)).toBe("Medium");
    expect(weightToFontStyle(600)).toBe("Semi Bold");
    expect(weightToFontStyle(700)).toBe("Bold");
    expect(weightToFontStyle(800)).toBe("Extra Bold");
    expect(weightToFontStyle(900)).toBe("Black");
  });

  it("produces a deterministic deduplicated fallback chain ending in Inter Regular", () => {
    const chain = resolveFontFallbackChain({
      family: "SF Pro Display",
      style: "SemiBold",
    });

    expect(chain).toEqual([
      { family: "SF Pro Display", style: "SemiBold" },
      { family: "SF Pro Display", style: "Regular" },
      { family: "Inter", style: "SemiBold" },
      { family: "Inter", style: "Semi Bold" },
      { family: "Inter", style: "Bold" },
      { family: "Inter", style: "Medium" },
      { family: "Inter", style: "Regular" },
    ]);
  });

  it("collects and deduplicates unique (family, style) pairs across nested frames", () => {
    const root: IRFrameNode = {
      id: "root",
      name: "Root",
      type: "FRAME",
      bounds: { x: 0, y: 0, width: 400, height: 400 },
      visible: true,
      opacity: 1,
      layoutMode: "VERTICAL",
      children: [
        {
          id: "t1",
          name: "Heading",
          type: "TEXT",
          bounds: { x: 0, y: 0, width: 200, height: 24 },
          visible: true,
          opacity: 1,
          characters: "Hello",
          fontFamily: "Roboto",
          fontWeight: 700,
          fontSize: 20,
        },
        {
          id: "child-frame",
          name: "Child",
          type: "FRAME",
          bounds: { x: 0, y: 30, width: 200, height: 100 },
          visible: true,
          opacity: 1,
          layoutMode: "NONE",
          children: [
            {
              id: "t2",
              name: "Duplicate Heading",
              type: "TEXT",
              bounds: { x: 0, y: 0, width: 200, height: 24 },
              visible: true,
              opacity: 1,
              characters: "World",
              fontFamily: "Roboto",
              fontStyle: "Bold",
              fontSize: 18,
            },
            {
              id: "t3",
              name: "Body",
              type: "TEXT",
              bounds: { x: 0, y: 30, width: 200, height: 20 },
              visible: true,
              opacity: 1,
              characters: "Caption",
              fontFamily: "Inter",
              fontSize: 14,
            },
          ],
        },
      ],
    };

    const fonts = collectUniqueFonts(root);
    expect(fonts).toEqual([
      { family: "Roboto", style: "Bold" },
      { family: "Inter", style: "Regular" },
    ]);
  });

  it("falls back deterministically without throwing when fonts are missing and respects bounded concurrency", async () => {
    const available = new Set([
      fontKey({ family: "Inter", style: "SemiBold" }),
      fontKey({ family: "Inter", style: "Regular" }),
    ]);

    let active = 0;
    let maxActive = 0;

    const loader = async (font: FontDescriptor) => {
      active++;
      maxActive = Math.max(maxActive, active);
      await new Promise((resolve) => setTimeout(resolve, 5));
      active--;
      if (!available.has(fontKey(font))) {
        throw new Error(`Missing font: ${font.family} ${font.style}`);
      }
    };

    const requested: FontDescriptor[] = [
      { family: "UnknownSans", style: "SemiBold" },
      { family: "AnotherMissing", style: "Bold" },
      { family: "Inter", style: "Regular" },
      { family: "CustomMono", style: "Light" },
      { family: "BrandDisplay", style: "Medium" },
    ];

    const resolved = await preloadFonts(requested, loader, 2);

    expect(maxActive).toBeLessThanOrEqual(2);
    expect(resolved.get(fontKey(requested[0]))).toEqual({
      family: "Inter",
      style: "SemiBold",
    });
    expect(resolved.get(fontKey(requested[1]))).toEqual({
      family: "Inter",
      style: "SemiBold",
    });
    expect(resolved.get(fontKey(requested[2]))).toEqual({
      family: "Inter",
      style: "Regular",
    });
    expect(resolved.get(fontKey(requested[3]))).toEqual({
      family: "Inter",
      style: "Regular",
    });
  });
});
