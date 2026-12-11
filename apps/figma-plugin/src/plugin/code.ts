figma.showUI(__html__, { width: 400, height: 520 });

figma.ui.onmessage = async (msg: { type: string; payload?: unknown }) => {
  if (msg.type === "RENDER_IR") {
    // Phase 1: Chunked node renderer + font preloader
    figma.notify("IR renderer skeleton ready for Phase 1 implementation.");
  }
};
