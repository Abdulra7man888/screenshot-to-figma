import type { Color } from "@snapfigma/ir-schema";

export interface FigmaColorWithOpacity {
  rgb: { r: number; g: number; b: number };
  rgba: { r: number; g: number; b: number; a: number };
  opacity: number;
}

export function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, value));
}

function parseHexColor(hex: string): FigmaColorWithOpacity {
  const raw = hex.slice(1);
  let r = 0;
  let g = 0;
  let b = 0;
  let a = 1;

  if (raw.length === 3 || raw.length === 4) {
    r = parseInt(raw[0] + raw[0], 16) / 255;
    g = parseInt(raw[1] + raw[1], 16) / 255;
    b = parseInt(raw[2] + raw[2], 16) / 255;
    if (raw.length === 4) {
      a = parseInt(raw[3] + raw[3], 16) / 255;
    }
  } else if (raw.length === 6 || raw.length === 8) {
    r = parseInt(raw.slice(0, 2), 16) / 255;
    g = parseInt(raw.slice(2, 4), 16) / 255;
    b = parseInt(raw.slice(4, 6), 16) / 255;
    if (raw.length === 8) {
      a = parseInt(raw.slice(6, 8), 16) / 255;
    }
  } else {
    throw new Error(`Invalid hex color: ${hex}`);
  }

  return {
    rgb: { r: clamp01(r), g: clamp01(g), b: clamp01(b) },
    rgba: { r: clamp01(r), g: clamp01(g), b: clamp01(b), a: clamp01(a) },
    opacity: clamp01(a),
  };
}

const RGBA_EXTRACT_REGEX =
  /^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*(0|1|0?\.\d+|1\.0+))?\s*\)$/;

function parseRgbaString(value: string): FigmaColorWithOpacity {
  const match = RGBA_EXTRACT_REGEX.exec(value.trim());
  if (!match) {
    throw new Error(`Invalid rgb/rgba color: ${value}`);
  }

  const r = clamp01(Number(match[1]) / 255);
  const g = clamp01(Number(match[2]) / 255);
  const b = clamp01(Number(match[3]) / 255);
  const a = match[4] !== undefined ? clamp01(Number(match[4])) : 1;

  return {
    rgb: { r, g, b },
    rgba: { r, g, b, a },
    opacity: a,
  };
}

export function parseColorToFigma(
  color: Color,
  overrideOpacity?: number
): FigmaColorWithOpacity {
  let parsed: FigmaColorWithOpacity;

  if (typeof color === "string") {
    const trimmed = color.trim();
    parsed = trimmed.startsWith("#")
      ? parseHexColor(trimmed)
      : parseRgbaString(trimmed);
  } else {
    const r = clamp01(color.r);
    const g = clamp01(color.g);
    const b = clamp01(color.b);
    const a = clamp01(color.a ?? 1);
    parsed = {
      rgb: { r, g, b },
      rgba: { r, g, b, a },
      opacity: a,
    };
  }

  if (overrideOpacity !== undefined) {
    const combined = clamp01(parsed.opacity * clamp01(overrideOpacity));
    return {
      rgb: parsed.rgb,
      rgba: { ...parsed.rgb, a: combined },
      opacity: combined,
    };
  }

  return parsed;
}

export function colorToHex(color: Color): string {
  const { rgb } = parseColorToFigma(color);
  const toByte = (v: number) =>
    Math.round(clamp01(v) * 255)
      .toString(16)
      .padStart(2, "0");
  return `#${toByte(rgb.r)}${toByte(rgb.g)}${toByte(rgb.b)}`;
}
