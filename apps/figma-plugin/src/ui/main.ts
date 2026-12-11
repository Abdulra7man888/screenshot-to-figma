import type { PluginToUIMessage, UIToPluginMessage } from "../shared/messages";
import {
  cropImageNodesFromScreenshot,
  generatePlaceholderImages,
  loadImageFile,
  type LoadedImage,
} from "./cropper";
import { createMockIRDocument } from "./mockIr";

const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

const dropzone = document.getElementById("dropzone") as HTMLDivElement;
const fileInput = document.getElementById("file-input") as HTMLInputElement;
const fileMeta = document.getElementById("file-meta") as HTMLDivElement;
const mockIrBtn = document.getElementById("mock-ir-btn") as HTMLButtonElement;
const progressSection = document.getElementById(
  "progress-section"
) as HTMLDivElement;
const progressStage = document.getElementById(
  "progress-stage"
) as HTMLSpanElement;
const progressPercent = document.getElementById(
  "progress-percent"
) as HTMLSpanElement;
const progressFill = document.getElementById("progress-fill") as HTMLDivElement;
const statusBanner = document.getElementById("status-banner") as HTMLDivElement;

let uploadedScreenshot: LoadedImage | null = null;

function postToPlugin(message: UIToPluginMessage): void {
  parent.postMessage({ pluginMessage: message }, "*");
}

function setProgress(percent: number, stage: string): void {
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  progressSection.classList.add("visible");
  progressStage.textContent = stage;
  progressPercent.textContent = `${clamped}%`;
  progressFill.style.width = `${clamped}%`;
}

function clearStatus(): void {
  statusBanner.className = "status-banner";
  statusBanner.innerHTML = "";
}

function showError(message: string, details?: string[]): void {
  statusBanner.className = "status-banner visible error";
  statusBanner.textContent = message;

  if (details && details.length > 0) {
    const list = document.createElement("ul");
    list.className = "error-details";
    for (const item of details) {
      const li = document.createElement("li");
      li.textContent = item;
      list.appendChild(li);
    }
    statusBanner.appendChild(list);
  }
}

function showSuccess(message: string): void {
  statusBanner.className = "status-banner visible success";
  statusBanner.textContent = message;
}

async function handleFileSelection(file: File | undefined): Promise<void> {
  if (!file) return;
  clearStatus();

  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    showError(
      `Unsupported file type "${file.type || "unknown"}". Please upload a PNG, JPG, or WebP image.`
    );
    return;
  }

  try {
    uploadedScreenshot = await loadImageFile(file);
    const kb = Math.round(file.size / 1024);
    fileMeta.textContent = `Loaded: ${file.name} (${uploadedScreenshot.width}x${uploadedScreenshot.height}px, ${kb} KB)`;
    fileMeta.classList.add("visible");
  } catch (error) {
    uploadedScreenshot = null;
    fileMeta.classList.remove("visible");
    showError(
      error instanceof Error ? error.message : "Failed to load screenshot."
    );
  }
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    fileInput.click();
  }
});

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
  const file = event.dataTransfer?.files?.[0];
  void handleFileSelection(file);
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  void handleFileSelection(file);
});

mockIrBtn.addEventListener("click", async () => {
  clearStatus();
  mockIrBtn.disabled = true;

  try {
    setProgress(2, "Preparing IR & cropping image assets...");
    const doc = uploadedScreenshot
      ? createMockIRDocument(uploadedScreenshot.width, uploadedScreenshot.height)
      : createMockIRDocument();

    const images = uploadedScreenshot
      ? await cropImageNodesFromScreenshot(doc, uploadedScreenshot.image)
      : await generatePlaceholderImages(doc);

    postToPlugin({
      type: "RENDER_IR",
      payload: {
        ir: doc,
        images,
        referenceImage: uploadedScreenshot?.bytes,
      },
    });
  } catch (error) {
    mockIrBtn.disabled = false;
    showError(
      error instanceof Error
        ? error.message
        : "Failed to prepare IR payload."
    );
  }
});

window.onmessage = (event: MessageEvent<{ pluginMessage?: PluginToUIMessage }>) => {
  const msg = event.data?.pluginMessage;
  if (!msg) return;

  if (msg.type === "PROGRESS") {
    setProgress(msg.percent, msg.stage);
  } else if (msg.type === "COMPLETE") {
    mockIrBtn.disabled = false;
    setProgress(100, "Complete");
    showSuccess(
      `Rendered ${msg.nodeCount} nodes in ${msg.durationMs}ms.`
    );
  } else if (msg.type === "ERROR") {
    mockIrBtn.disabled = false;
    showError(msg.message, msg.details);
  }
};
