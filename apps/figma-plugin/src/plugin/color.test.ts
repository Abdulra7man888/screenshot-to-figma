import { describe, expect, it } from "vitest";
import { clamp01, colorToHex, parseColorToFigma } from "./color";

describe("color converter", () => {
  it("converts 3-digit, 4-digit, 6-digit, and 8-digit hex colors", () => {
    const shortHex = parseColorToFigma("#f0a");
    expect(shortHex.rgb.r).toBeCloseTo(1);
    expect(shortHex.rgb.g).toBeCloseTo(0);
    expect(shortHex.rgb.b).toBeCloseTo(170 / 255);
    expect(shortHex.opacity).toBe(1);

    const shortHexAlpha = parseColorToFigma("#0f08");
    expect(shortHexAlpha.rgb.g).toBeCloseTo(1);
    expect(shortHexAlpha.opacity).toBeCloseTo(0x88 / 255);

    const fullHex = parseColorToFigma("#0F172A");
    expect(fullHex.rgb.r).toBeCloseTo(15 / 255);
    expect(fullHex.rgb.g).toBeCloseTo(23 / 255);
    expect(fullHex.rgb.b).toBeCloseTo(42 / 255);
    expect(fullHex.opacity).toBe(1);

    const fullHexAlpha = parseColorToFigma("#FFFFFF80");
    expect(fullHexAlpha.rgb).toEqual({ r: 1, g: 1, b: 1 });
    expect(fullHexAlpha.opacity).toBeCloseTo(128 / 255);
  });

  it("converts rgb() and rgba() strings", () => {
    const rgb = parseColorToFigma("rgb(255, 128, 0)");
    expect(rgb.rgb.r).toBe(1);
    expect(rgb.rgb.g).toBeCloseTo(128 / 255);
    expect(rgb.rgb.b).toBe(0);
    expect(rgb.opacity).toBe(1);

    const rgba = parseColorToFigma("rgba(15, 23, 42, 0.25)");
    expect(rgba.rgb.r).toBeCloseTo(15 / 255);
    expect(rgba.rgba.a).toBeCloseTo(0.25);
    expect(rgba.opacity).toBeCloseTo(0.25);
  });

  it("converts normalized RGBA objects and multiplies overrideOpacity", () => {
    const parsed = parseColorToFigma({ r: 0.5, g: 0.25, b: 0.75, a: 0.8 }, 0.5);
    expect(parsed.rgb).toEqual({ r: 0.5, g: 0.25, b: 0.75 });
    expect(parsed.opacity).toBeCloseTo(0.4);
    expect(parsed.rgba.a).toBeCloseTo(0.4);
  });

  it("formats colors back to hex and clamps values cleanly", () => {
    expect(colorToHex("rgb(255, 0, 128)")).toBe("#ff0080");
    expect(colorToHex({ r: 0, g: 1, b: 0, a: 1 })).toBe("#00ff00");
    expect(clamp01(-0.5)).toBe(0);
    expect(clamp01(1.5)).toBe(1);
    expect(clamp01(Number.NaN)).toBe(0);
  });

  it("throws on malformed color strings", () => {
    expect(() => parseColorToFigma("#12345")).toThrow();
    expect(() => parseColorToFigma("not-a-color")).toThrow();
  });
});
