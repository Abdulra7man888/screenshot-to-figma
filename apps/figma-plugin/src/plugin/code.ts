import type { PluginToUIMessage, UIToPluginMessage } from "../shared/messages";
import { renderDesignDocument } from "./renderer";

figma.showUI(__html__, { width: 420, height: 560, themeColors: true });

function sendToUI(message: PluginToUIMessage): void {
  figma.ui.postMessage(message);
}

figma.ui.onmessage = async (msg: UIToPluginMessage) => {
  if (!msg || typeof msg !== "object") return;

  if (msg.type === "RENDER_IR") {
    try {
      await renderDesignDocument(msg.payload, sendToUI);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Unknown rendering error";
      sendToUI({ type: "ERROR", message });
    }
  } else if (msg.type === "CANCEL") {
    figma.closePlugin();
  }
};
