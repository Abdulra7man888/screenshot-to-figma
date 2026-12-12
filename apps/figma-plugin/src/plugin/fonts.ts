import type { FrameNode as IRFrameNode, IRNode, TextNode as IRTextNode } from "@snapfigma/ir-schema";

export interface FontDescriptor {
  family: string;
  style: string;
}

export type FontLoader = (font: FontDescriptor) => Promise<void>;

export const DEFAULT_FALLBACK_FAMILY = "Inter";

const WEIGHT_TO_STYLE: ReadonlyArray<{ maxWeight: number; style: string }> = [
  { maxWeight: 250, style: "Thin" },
  { maxWeight: 350, style: "Light" },
  { maxWeight: 450, style: "Regular" },
  { maxWeight: 550, style: "Medium" },
  { maxWeight: 650, style: "Semi Bold" },
  { maxWeight: 750, style: "Bold" },
  { maxWeight: 850, style: "Extra Bold" },
  { maxWeight: 950, style: "Black" },
];

const INTER_STYLE_FALLBACKS: Readonly<Record<string, readonly string[]>> = {
  Thin: ["Regular"],
  "Extra Light": ["ExtraLight", "Light", "Regular"],
  ExtraLight: ["Extra Light", "Light", "Regular"],
  Light: ["Regular"],
  Regular: [],
  Medium: ["Regular"],
  "Semi Bold": ["SemiBold", "Bold", "Medium", "Regular"],
  SemiBold: ["Semi Bold", "Bold", "Medium", "Regular"],
  Bold: ["Semi Bold", "SemiBold", "Regular"],
  "Extra Bold": ["ExtraBold", "Bold", "Regular"],
  ExtraBold: ["Extra Bold", "Bold", "Regular"],
  Black: ["Bold", "Regular"],
  Italic: ["Regular"],
  "Medium Italic": ["Medium", "Regular"],
  "Semi Bold Italic": ["SemiBold Italic", "Semi Bold", "Bold", "Regular"],
  "SemiBold Italic": ["Semi Bold Italic", "Semi Bold", "Bold", "Regular"],
  "Bold Italic": ["Bold", "Regular"],
};

export function fontKey(font: FontDescriptor): string {
  return `${font.family}::${font.style}`;
}

export function weightToFontStyle(weight?: number): string {
  if (weight === undefined) return "Regular";
  for (const entry of WEIGHT_TO_STYLE) {
    if (weight <= entry.maxWeight) {
      return entry.style;
    }
  }
  return "Black";
}

export function getTextNodeFont(node: IRTextNode): FontDescriptor {
  const family = node.fontFamily.trim() || DEFAULT_FALLBACK_FAMILY;
  const style = node.fontStyle?.trim() || weightToFontStyle(node.fontWeight);
  return { family, style };
}

/**
 * Produces a deterministic ordered fallback chain for a requested font:
 * 1. Exact requested (family, style)
 * 2. Requested family with "Regular" (if different)
 * 3. Inter with requested style (if family !== "Inter")
 * 4. Inter style fallbacks (e.g., SemiBold -> Bold -> Medium -> Regular)
 * 5. Inter Regular (guaranteed final fallback)
 */
export function resolveFontFallbackChain(
  requested: FontDescriptor
): FontDescriptor[] {
  const chain: FontDescriptor[] = [];
  const seen = new Set<string>();

  const push = (family: string, style: string) => {
    const candidate = { family, style };
    const key = fontKey(candidate);
    if (!seen.has(key)) {
      seen.add(key);
      chain.push(candidate);
    }
  };

  push(requested.family, requested.style);
  if (requested.style !== "Regular") {
    push(requested.family, "Regular");
  }

  push(DEFAULT_FALLBACK_FAMILY, requested.style);
  const styleFallbacks = INTER_STYLE_FALLBACKS[requested.style] ?? [];
  for (const fallbackStyle of styleFallbacks) {
    push(DEFAULT_FALLBACK_FAMILY, fallbackStyle);
  }
  push(DEFAULT_FALLBACK_FAMILY, "Regular");

  return chain;
}

export function collectUniqueFonts(root: IRFrameNode): FontDescriptor[] {
  const seen = new Map<string, FontDescriptor>();

  const walk = (node: IRNode) => {
    if (node.type === "TEXT") {
      const font = getTextNodeFont(node);
      const key = fontKey(font);
      if (!seen.has(key)) {
        seen.set(key, font);
      }
      return;
    }
    if (node.type === "FRAME") {
      for (const child of node.children) {
        walk(child);
      }
    }
  };

  walk(root);
  return Array.from(seen.values());
}

/**
 * Preloads all unique fonts with bounded concurrency and deterministic fallback resolution.
 * Returns a Map from requested `fontKey(font)` -> actually loaded `FontDescriptor`.
 * Never throws on missing fonts as long as at least one fallback (e.g. Inter Regular) loads.
 */
export async function preloadFonts(
  fonts: readonly FontDescriptor[],
  loadFont: FontLoader,
  concurrency = 6
): Promise<Map<string, FontDescriptor>> {
  const resolved = new Map<string, FontDescriptor>();
  if (fonts.length === 0) return resolved;

  const limit = Math.max(1, Math.floor(concurrency));
  let cursor = 0;

  const resolveSingle = async (requested: FontDescriptor): Promise<void> => {
    const chain = resolveFontFallbackChain(requested);
    for (const candidate of chain) {
      try {
        await loadFont(candidate);
        resolved.set(fontKey(requested), candidate);
        return;
      } catch {
        // Try next deterministic fallback
      }
    }
    // Final safety: map to Inter Regular even if loader failed all attempts
    resolved.set(fontKey(requested), {
      family: DEFAULT_FALLBACK_FAMILY,
      style: "Regular",
    });
  };

  const worker = async () => {
    while (cursor < fonts.length) {
      const index = cursor++;
      const font = fonts[index];
      if (font) {
        await resolveSingle(font);
      }
    }
  };

  const workers = Array.from({ length: Math.min(limit, fonts.length) }, () =>
    worker()
  );
  await Promise.all(workers);

  return resolved;
}
