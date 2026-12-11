import { describe, expect, it } from "vitest";
import {
  BoundsSchema,
  ColorSchema,
  DesignDocumentSchema,
  EffectSchema,
  FillSchema,
  FrameNodeSchema,
  IRNodeSchema,
  ImageNodeSchema,
  LineHeightSchema,
  PaddingSchema,
  StrokeSchema,
  TextNodeSchema,
  VectorNodeSchema,
  type DesignDocument,
  type FrameNode,
} from "./index.js";

describe("Primitives & Geometry", () => {
  it("validates BoundsSchema and rejects negative dimensions", () => {
    expect(
      BoundsSchema.parse({ x: -10, y: 20, width: 100, height: 0 })
    ).toEqual({ x: -10, y: 20, width: 100, height: 0 });

    expect(
      BoundsSchema.safeParse({ x: 0, y: 0, width: -1, height: 10 }).success
    ).toBe(false);
    expect(
      BoundsSchema.safeParse({ x: 0, y: 0, width: 10, height: -5 }).success
    ).toBe(false);
  });

  it("validates hex, rgb/rgba strings, and normalized RGBA objects in ColorSchema", () => {
    expect(ColorSchema.safeParse("#fff").success).toBe(true);
    expect(ColorSchema.safeParse("#1a2b3c").success).toBe(true);
    expect(ColorSchema.safeParse("#1a2b3c80").success).toBe(true);
    expect(ColorSchema.safeParse("rgb(255, 128, 0)").success).toBe(true);
    expect(ColorSchema.safeParse("rgba(0, 128, 255, 0.75)").success).toBe(true);
    expect(ColorSchema.safeParse("rgba(0, 0, 0, 1)").success).toBe(true);
    expect(ColorSchema.parse({ r: 0.2, g: 0.4, b: 0.6 })).toEqual({
      r: 0.2,
      g: 0.4,
      b: 0.6,
      a: 1,
    });
  });

  it("rejects malformed colors in ColorSchema", () => {
    expect(ColorSchema.safeParse("red").success).toBe(false);
    expect(ColorSchema.safeParse("#12345").success).toBe(false);
    expect(ColorSchema.safeParse("#GGGGGG").success).toBe(false);
    expect(ColorSchema.safeParse("rgba(256, 0, 0, 1)").success).toBe(false);
    expect(ColorSchema.safeParse("rgba(0, 0, 0, 1.5)").success).toBe(false);
    expect(ColorSchema.safeParse("rgb(0, 0, 0, 0.5)").success).toBe(false);
    expect(ColorSchema.safeParse({ r: 1.2, g: 0, b: 0, a: 1 }).success).toBe(
      false
    );
  });

  it("applies defaults and rejects negative values in PaddingSchema", () => {
    expect(PaddingSchema.parse({})).toEqual({
      top: 0,
      right: 0,
      bottom: 0,
      left: 0,
    });
    expect(PaddingSchema.parse({ top: 12, left: 16 })).toEqual({
      top: 12,
      right: 0,
      bottom: 0,
      left: 16,
    });
    expect(PaddingSchema.safeParse({ top: -4 }).success).toBe(false);
  });
});

describe("Styling Schemas (Fill, Stroke, Effect)", () => {
  it("validates all FillSchema variants and rejects invalid gradients", () => {
    expect(
      FillSchema.safeParse({ type: "SOLID", color: "#0F172A", opacity: 0.9 })
        .success
    ).toBe(true);
    expect(
      FillSchema.safeParse({
        type: "GRADIENT_LINEAR",
        angle: 90,
        stops: [
          { position: 0, color: "#000000" },
          { position: 1, color: "#FFFFFF" },
        ],
      }).success
    ).toBe(true);
    expect(
      FillSchema.safeParse({
        type: "IMAGE",
        assetId: "hero-bg",
        scaleMode: "FILL",
      }).success
    ).toBe(true);

    // Fewer than 2 gradient stops should fail
    expect(
      FillSchema.safeParse({
        type: "GRADIENT_LINEAR",
        stops: [{ position: 0, color: "#000000" }],
      }).success
    ).toBe(false);
    // Unknown fill type should fail
    expect(
      FillSchema.safeParse({ type: "PATTERN", color: "#000" }).success
    ).toBe(false);
  });

  it("validates StrokeSchema and defaults align to INSIDE", () => {
    const stroke = StrokeSchema.parse({ color: "#E2E8F0", weight: 1 });
    expect(stroke.align).toBe("INSIDE");

    expect(
      StrokeSchema.safeParse({ color: "#E2E8F0", weight: -2 }).success
    ).toBe(false);
  });

  it("validates EffectSchema variants and rejects negative blur radius", () => {
    expect(
      EffectSchema.safeParse({
        type: "DROP_SHADOW",
        color: "rgba(0, 0, 0, 0.15)",
        offset: { x: 0, y: 4 },
        radius: 12,
        spread: 0,
      }).success
    ).toBe(true);
    expect(
      EffectSchema.safeParse({
        type: "BACKGROUND_BLUR",
        radius: 16,
      }).success
    ).toBe(true);
    expect(
      EffectSchema.safeParse({
        type: "LAYER_BLUR",
        radius: -5,
      }).success
    ).toBe(false);
  });
});

describe("IRNodeSchema & Nested Auto Layout Trees", () => {
  it("validates a complete nested Auto Layout DesignDocument with all node types", () => {
    const rawDoc = {
      version: "1.0" as const,
      canvas: {
        width: 1440,
        height: 900,
        backgroundColor: "#F8FAFC",
      },
      assets: {
        "avatar-1": {
          type: "IMAGE" as const,
          uri: "https://cdn.example.com/avatar.png",
          mimeType: "image/png",
          width: 256,
          height: 256,
        },
      },
      root: {
        id: "root-frame",
        name: "Page",
        type: "FRAME" as const,
        bounds: { x: 0, y: 0, width: 1440, height: 900 },
        layoutMode: "VERTICAL" as const,
        primaryAxisAlignItems: "MIN" as const,
        counterAxisAlignItems: "CENTER" as const,
        itemSpacing: 24,
        padding: { top: 32, right: 48, bottom: 32, left: 48 },
        fills: [{ type: "SOLID" as const, color: "#F8FAFC" }],
        children: [
          {
            id: "header-card",
            name: "Profile Card",
            type: "FRAME" as const,
            bounds: { x: 48, y: 32, width: 640, height: 96 },
            layoutMode: "HORIZONTAL" as const,
            primaryAxisAlignItems: "SPACE_BETWEEN" as const,
            counterAxisAlignItems: "CENTER" as const,
            itemSpacing: 16,
            padding: { top: 16, right: 20, bottom: 16, left: 20 },
            cornerRadius: 12,
            fills: [{ type: "SOLID" as const, color: "#FFFFFF" }],
            strokes: [{ color: "#E2E8F0", weight: 1 }],
            effects: [
              {
                type: "DROP_SHADOW" as const,
                color: "rgba(15, 23, 42, 0.08)",
                offset: { x: 0, y: 2 },
                radius: 8,
              },
            ],
            children: [
              {
                id: "avatar-img",
                name: "User Avatar",
                type: "IMAGE" as const,
                bounds: { x: 20, y: 16, width: 64, height: 64 },
                assetId: "avatar-1",
                cropBox: { x: 0, y: 0, width: 256, height: 256 },
                scaleMode: "CROP" as const,
                cornerRadius: 32,
              },
              {
                id: "user-info",
                name: "User Info",
                type: "FRAME" as const,
                bounds: { x: 100, y: 20, width: 420, height: 56 },
                layoutMode: "VERTICAL" as const,
                primaryAxisAlignItems: "CENTER" as const,
                counterAxisAlignItems: "MIN" as const,
                itemSpacing: 4,
                children: [
                  {
                    id: "user-name",
                    name: "Name",
                    type: "TEXT" as const,
                    bounds: { x: 0, y: 0, width: 200, height: 28 },
                    characters: "Jane Doe",
                    fontFamily: "Inter",
                    fontStyle: "SemiBold",
                    fontWeight: 600,
                    fontSize: 20,
                    lineHeight: { value: 28, unit: "PIXELS" as const },
                    color: "#0F172A",
                  },
                  {
                    id: "user-role",
                    name: "Role",
                    type: "TEXT" as const,
                    bounds: { x: 0, y: 32, width: 240, height: 20 },
                    characters: "Staff Product Designer",
                    fontFamily: "Inter",
                    fontWeight: 400,
                    fontSize: 14,
                    color: "#64748B",
                  },
                ],
              },
              {
                id: "chevron-icon",
                name: "Chevron Right",
                type: "VECTOR" as const,
                bounds: { x: 596, y: 36, width: 24, height: 24 },
                iconLibrary: "lucide",
                iconName: "chevron-right",
                svgPath: "M9 18l6-6-6-6",
                color: "#94A3B8",
              },
            ],
          },
        ],
      },
    };

    const parsed: DesignDocument = DesignDocumentSchema.parse(rawDoc);
    expect(parsed.version).toBe("1.0");
    expect(parsed.root.type).toBe("FRAME");
    expect(parsed.root.children).toHaveLength(1);

    const card = parsed.root.children[0] as FrameNode;
    expect(card.type).toBe("FRAME");
    expect(card.layoutMode).toBe("HORIZONTAL");
    expect(card.children).toHaveLength(3);
    expect(card.children[0]?.type).toBe("IMAGE");
    expect(card.children[1]?.type).toBe("FRAME");
    expect(card.children[2]?.type).toBe("VECTOR");
  });

  it("rejects malformed nodes and invalid discriminated union types", () => {
    // Unknown node type
    expect(
      IRNodeSchema.safeParse({
        id: "n1",
        name: "Unknown",
        type: "GROUP",
        bounds: { x: 0, y: 0, width: 10, height: 10 },
      }).success
    ).toBe(false);

    // TextNode missing required fontFamily and fontSize
    expect(
      TextNodeSchema.safeParse({
        id: "t1",
        name: "Broken Text",
        type: "TEXT",
        bounds: { x: 0, y: 0, width: 100, height: 20 },
        characters: "Hello",
      }).success
    ).toBe(false);

    // ImageNode with invalid scaleMode
    expect(
      ImageNodeSchema.safeParse({
        id: "i1",
        name: "Broken Image",
        type: "IMAGE",
        bounds: { x: 0, y: 0, width: 100, height: 100 },
        assetId: "asset-1",
        scaleMode: "STRETCH",
      }).success
    ).toBe(false);

    // VectorNode with empty svgPath
    expect(
      VectorNodeSchema.safeParse({
        id: "v1",
        name: "Empty Vector",
        type: "VECTOR",
        bounds: { x: 0, y: 0, width: 24, height: 24 },
        svgPath: "",
      }).success
    ).toBe(false);

    // FrameNode with invalid Auto Layout mode
    expect(
      FrameNodeSchema.safeParse({
        id: "f1",
        name: "Bad Frame",
        type: "FRAME",
        bounds: { x: 0, y: 0, width: 100, height: 100 },
        layoutMode: "GRID",
      }).success
    ).toBe(false);

    // Malformed deeply nested child inside FrameNode
    expect(
      FrameNodeSchema.safeParse({
        id: "f-outer",
        name: "Outer",
        type: "FRAME",
        bounds: { x: 0, y: 0, width: 200, height: 200 },
        children: [
          {
            id: "f-inner",
            name: "Inner",
            type: "FRAME",
            bounds: { x: 0, y: 0, width: 100, height: 100 },
            children: [
              {
                id: "bad-leaf",
                name: "Bad Text",
                type: "TEXT",
                bounds: { x: 0, y: 0, width: 50, height: 20 },
                characters: "Oops",
                fontFamily: "Inter",
                fontSize: -12,
              },
            ],
          },
        ],
      }).success
    ).toBe(false);
  });

  it("validates LineHeightSchema including AUTO without value, PIXELS/PERCENT with value, and numeric shorthand", () => {
    expect(LineHeightSchema.safeParse({ unit: "AUTO" }).success).toBe(true);
    expect(LineHeightSchema.safeParse(24).success).toBe(true);
    expect(
      LineHeightSchema.safeParse({ value: 28, unit: "PIXELS" }).success
    ).toBe(true);
    expect(
      LineHeightSchema.safeParse({ value: 150, unit: "PERCENT" }).success
    ).toBe(true);

    // PIXELS and PERCENT still require positive value
    expect(LineHeightSchema.safeParse({ unit: "PIXELS" }).success).toBe(false);
    expect(LineHeightSchema.safeParse({ unit: "PERCENT" }).success).toBe(false);
    expect(
      LineHeightSchema.safeParse({ value: 0, unit: "PIXELS" }).success
    ).toBe(false);

    // Works inside TextNodeSchema
    expect(
      TextNodeSchema.safeParse({
        id: "t-auto",
        name: "Auto Line Height Text",
        type: "TEXT",
        bounds: { x: 0, y: 0, width: 120, height: 24 },
        characters: "Auto line height",
        fontFamily: "Inter",
        fontSize: 16,
        lineHeight: { unit: "AUTO" },
      }).success
    ).toBe(true);
  });

  it("enforces VectorNode requires either svgPath or both iconLibrary and iconName", () => {
    const baseVector = {
      id: "v-1",
      name: "Icon",
      type: "VECTOR" as const,
      bounds: { x: 0, y: 0, width: 24, height: 24 },
    };

    // Valid: svgPath only
    expect(
      VectorNodeSchema.safeParse({ ...baseVector, svgPath: "M0 0L24 24" })
        .success
    ).toBe(true);
    // Valid: iconLibrary + iconName
    expect(
      VectorNodeSchema.safeParse({
        ...baseVector,
        iconLibrary: "lucide",
        iconName: "search",
      }).success
    ).toBe(true);

    // Invalid: neither svgPath nor iconLibrary+iconName
    expect(VectorNodeSchema.safeParse(baseVector).success).toBe(false);
    expect(IRNodeSchema.safeParse(baseVector).success).toBe(false);

    // Invalid: only iconLibrary or only iconName without svgPath
    expect(
      VectorNodeSchema.safeParse({ ...baseVector, iconLibrary: "lucide" })
        .success
    ).toBe(false);
    expect(
      IRNodeSchema.safeParse({ ...baseVector, iconName: "search" }).success
    ).toBe(false);
  });

  it("rejects DesignDocument with wrong version or non-Frame root", () => {
    expect(
      DesignDocumentSchema.safeParse({
        version: "2.0",
        canvas: { width: 800, height: 600, backgroundColor: "#FFFFFF" },
        assets: {},
        root: {
          id: "root",
          name: "Root",
          type: "FRAME",
          bounds: { x: 0, y: 0, width: 800, height: 600 },
        },
      }).success
    ).toBe(false);

    expect(
      DesignDocumentSchema.safeParse({
        version: "1.0",
        canvas: { width: 800, height: 600, backgroundColor: "#FFFFFF" },
        assets: {},
        root: {
          id: "root",
          name: "Not a Frame",
          type: "TEXT",
          bounds: { x: 0, y: 0, width: 100, height: 20 },
          characters: "Hi",
          fontFamily: "Inter",
          fontSize: 16,
        },
      }).success
    ).toBe(false);
  });
});
