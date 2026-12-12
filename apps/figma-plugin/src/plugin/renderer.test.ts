import { afterEach, describe, expect, it, vi } from "vitest";
import type { DesignDocument } from "@snapfigma/ir-schema";
import { renderDesignDocument } from "./renderer";

interface MockNode {
  type: string;
  name: string;
  visible: boolean;
  opacity: number;
  x: number;
  y: number;
  width: number;
  height: number;
  layoutMode?: string;
  primaryAxisSizingMode?: string;
  counterAxisSizingMode?: string;
  clipsContent?: boolean;
  textAutoResize?: string;
  characters?: string;
  fontSize?: number;
  fontName?: { family: string; style: string };
  fills?: unknown[];
  children: MockNode[];
  resize: ReturnType<typeof vi.fn>;
  appendChild: ReturnType<typeof vi.fn>;
}

function createMockFigma() {
  const createdNodes: MockNode[] = [];
  const pageChildren: MockNode[] = [];

  const makeNode = (type: string): MockNode => {
    const node: MockNode = {
      type,
      name: "",
      visible: true,
      opacity: 1,
      x: 0,
      y: 0,
      width: 100,
      height: 20,
      children: [],
      resize: vi.fn((w: number, h: number) => {
        node.width = w;
        node.height = h;
      }),
      appendChild: vi.fn((child: MockNode) => {
        node.children.push(child);
      }),
    };
    createdNodes.push(node);
    return node;
  };

  const mockFigma = {
    createFrame: vi.fn(() => makeNode("FRAME")),
    createText: vi.fn(() => makeNode("TEXT")),
    createRectangle: vi.fn(() => makeNode("RECTANGLE")),
    createNodeFromSvg: vi.fn(() => makeNode("FRAME")),
    createImage: vi.fn(() => ({ hash: "mock-hash" })),
    loadFontAsync: vi.fn(async () => undefined),
    currentPage: {
      appendChild: vi.fn((child: MockNode) => {
        pageChildren.push(child);
      }),
      selection: [] as MockNode[],
    },
    viewport: {
      scrollAndZoomIntoView: vi.fn(),
    },
  };

  return { mockFigma, createdNodes, pageChildren };
}

describe("renderer fidelity behavior", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("respects textAutoResize WIDTH_AND_HEIGHT without calling text.resize and resizes width-only for HEIGHT", async () => {
    const { mockFigma, createdNodes } = createMockFigma();
    vi.stubGlobal("figma", mockFigma);

    const doc: DesignDocument = {
      version: "1.0",
      canvas: { width: 400, height: 300, backgroundColor: "#0F172A" },
      assets: {},
      root: {
        id: "root",
        name: "Root",
        type: "FRAME",
        bounds: { x: 0, y: 0, width: 400, height: 300 },
        visible: true,
        opacity: 1,
        layoutMode: "NONE",
        children: [
          {
            id: "single-line",
            name: "Single Line",
            type: "TEXT",
            bounds: { x: 20, y: 20, width: 48, height: 18 },
            visible: true,
            opacity: 1,
            characters: "Swap",
            fontFamily: "Inter",
            fontSize: 13,
            textAutoResize: "WIDTH_AND_HEIGHT",
          },
          {
            id: "multi-line",
            name: "Multi Line",
            type: "TEXT",
            bounds: { x: 20, y: 60, width: 200, height: 48 },
            visible: true,
            opacity: 1,
            characters: "Line 1\nLine 2",
            fontFamily: "Inter",
            fontSize: 14,
            textAutoResize: "HEIGHT",
          },
          {
            id: "fixed-box",
            name: "Fixed Box",
            type: "TEXT",
            bounds: { x: 20, y: 120, width: 150, height: 32 },
            visible: true,
            opacity: 1,
            characters: "Fixed",
            fontFamily: "Inter",
            fontSize: 14,
          },
        ],
      },
    };

    const messages: unknown[] = [];
    await renderDesignDocument({ ir: doc, images: {} }, (msg) => messages.push(msg));

    const textNodes = createdNodes.filter((n) => n.type === "TEXT");
    expect(textNodes).toHaveLength(3);

    const [singleLine, multiLine, fixedBox] = textNodes;
    expect(singleLine.textAutoResize).toBe("WIDTH_AND_HEIGHT");
    expect(singleLine.resize).not.toHaveBeenCalled();

    expect(multiLine.textAutoResize).toBe("HEIGHT");
    expect(multiLine.resize).toHaveBeenCalledTimes(1);
    expect(multiLine.resize).toHaveBeenCalledWith(200, 20);

    expect(fixedBox.resize).toHaveBeenCalledTimes(1);
    expect(fixedBox.resize).toHaveBeenCalledWith(150, 32);
  });

  it("positions children relative to parent origin when parent layoutMode is NONE", async () => {
    const { mockFigma, createdNodes } = createMockFigma();
    vi.stubGlobal("figma", mockFigma);

    const doc: DesignDocument = {
      version: "1.0",
      canvas: { width: 400, height: 400, backgroundColor: "#0F172A" },
      assets: {},
      root: {
        id: "root",
        name: "Root",
        type: "FRAME",
        bounds: { x: 0, y: 0, width: 400, height: 400 },
        visible: true,
        opacity: 1,
        layoutMode: "NONE",
        children: [
          {
            id: "card",
            name: "Holdings Card",
            type: "FRAME",
            bounds: { x: 24, y: 120, width: 352, height: 180 },
            visible: true,
            opacity: 1,
            layoutMode: "NONE",
            children: [
              {
                id: "card-title",
                name: "Top Holdings",
                type: "TEXT",
                bounds: { x: 40, y: 136, width: 120, height: 20 },
                visible: true,
                opacity: 1,
                characters: "Top Holdings",
                fontFamily: "Inter",
                fontSize: 14,
                textAutoResize: "WIDTH_AND_HEIGHT",
              },
            ],
          },
        ],
      },
    };

    await renderDesignDocument({ ir: doc, images: {} }, () => {});

    const cardNode = createdNodes.find((n) => n.name === "Holdings Card");
    const titleNode = createdNodes.find((n) => n.name === "Top Holdings");

    expect(cardNode).toBeDefined();
    expect(titleNode).toBeDefined();
    expect(cardNode?.x).toBe(24);
    expect(cardNode?.y).toBe(120);
    expect(titleNode?.x).toBe(16);
    expect(titleNode?.y).toBe(16);
  });

  it("locks FIXED sizing modes before resize so SPACE_BETWEEN frames do not collapse", async () => {
    const { mockFigma, createdNodes } = createMockFigma();
    vi.stubGlobal("figma", mockFigma);

    const doc: DesignDocument = {
      version: "1.0",
      canvas: { width: 1200, height: 80, backgroundColor: "#FFFFFF" },
      assets: {},
      root: {
        id: "root",
        name: "Header",
        type: "FRAME",
        bounds: { x: 0, y: 0, width: 1200, height: 80 },
        visible: true,
        opacity: 1,
        layoutMode: "HORIZONTAL",
        primaryAxisAlignItems: "SPACE_BETWEEN",
        counterAxisAlignItems: "CENTER",
        itemSpacing: 0,
        children: [],
      },
    };

    await renderDesignDocument({ ir: doc, images: {} }, () => {});

    const header = createdNodes[0];
    expect(header.layoutMode).toBe("HORIZONTAL");
    expect(header.primaryAxisSizingMode).toBe("FIXED");
    expect(header.counterAxisSizingMode).toBe("FIXED");
    expect(header.resize).toHaveBeenCalledWith(1200, 80);
    expect(header.clipsContent).toBe(true);
  });
});
