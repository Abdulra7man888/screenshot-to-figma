import type { DesignDocument } from "@snapfigma/ir-schema";
import type {
  BatchRenderItem,
  PluginToUIMessage,
  UIToPluginMessage,
} from "../shared/messages";
import {
  cropImageNodesFromScreenshot,
  generatePlaceholderImages,
  loadImageFile,
  type LoadedImage,
} from "./cropper";
import { createMockIRDocument } from "./mockIr";

const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const POLL_INTERVAL_MS = 500;

export type ConversionMode = "deterministic" | "hybrid";

interface JobCreateResponse {
  job_id: string;
  status: "QUEUED" | "PROCESSING" | "VERIFYING" | "COMPLETED" | "FAILED";
  cached: boolean;
  image_hash: string;
  mode?: ConversionMode;
  result?: DesignDocument | null;
}

interface JobStatusResponse {
  job_id: string;
  status: "QUEUED" | "PROCESSING" | "VERIFYING" | "COMPLETED" | "FAILED";
  progress: number;
  stage: string;
  cached: boolean;
  mode?: ConversionMode;
  result?: DesignDocument | null;
  error?: string | null;
}

const apiUrlInput = document.getElementById("api-url-input") as HTMLInputElement;
const dropzone = document.getElementById("dropzone") as HTMLDivElement;
const fileInput = document.getElementById("file-input") as HTMLInputElement;
const fileMeta = document.getElementById("file-meta") as HTMLDivElement;
const convertBtn = document.getElementById("convert-btn") as HTMLButtonElement;
const mockIrBtn = document.getElementById("mock-ir-btn") as HTMLButtonElement;
const batchImportBtn = document.getElementById(
  "batch-import-btn"
) as HTMLButtonElement;
const batchFileInput = document.getElementById(
  "batch-file-input"
) as HTMLInputElement;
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
const modeCardDeterministic = document.getElementById(
  "mode-card-deterministic"
) as HTMLLabelElement | null;
const modeCardHybrid = document.getElementById(
  "mode-card-hybrid"
) as HTMLLabelElement | null;
const modeRadios = Array.from(
  document.querySelectorAll<HTMLInputElement>('input[name="conversion-mode"]')
);

let uploadedFile: File | null = null;
let uploadedScreenshot: LoadedImage | null = null;
let selectedMode: ConversionMode = "deterministic";
let isBusy = false;

function getModeDisplayLabel(mode: ConversionMode): string {
  return mode === "hybrid"
    ? "Hybrid (Math + AI)"
    : "Pure Precision (No AI)";
}

function updateModeSelectionUI(): void {
  const checked = modeRadios.find((r) => r.checked)?.value;
  selectedMode = checked === "hybrid" ? "hybrid" : "deterministic";
  if (modeCardDeterministic) {
    modeCardDeterministic.classList.toggle(
      "selected",
      selectedMode === "deterministic"
    );
  }
  if (modeCardHybrid) {
    modeCardHybrid.classList.toggle("selected", selectedMode === "hybrid");
  }
  if (convertBtn) {
    convertBtn.textContent =
      selectedMode === "hybrid"
        ? "Convert (Hybrid — Math + AI)"
        : "Convert (Pure Precision)";
  }
}

for (const radio of modeRadios) {
  radio.addEventListener("change", updateModeSelectionUI);
}
updateModeSelectionUI();

function postToPlugin(message: UIToPluginMessage): void {
  parent.postMessage({ pluginMessage: message }, "*");
}

function setBusy(busy: boolean): void {
  isBusy = busy;
  mockIrBtn.disabled = busy;
  batchImportBtn.disabled = busy;
  for (const radio of modeRadios) {
    radio.disabled = busy;
  }
  convertBtn.disabled = busy || !uploadedFile || !uploadedScreenshot;
}

function getNormalizedApiUrl(): string {
  const raw = apiUrlInput.value.trim() || "http://localhost:8000";
  return raw.replace(/\/+$/, "");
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

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function extractHttpError(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: string; message?: string };
    if (body.detail) return body.detail;
    if (body.message) return body.message;
  } catch {
    // Fall back to HTTP status text
  }
  return `HTTP ${response.status} ${response.statusText}`.trim();
}

async function pollJobUntilComplete(
  apiUrl: string,
  jobId: string
): Promise<DesignDocument> {
  while (true) {
    let response: Response;
    try {
      response = await fetch(`${apiUrl}/v1/jobs/${encodeURIComponent(jobId)}`);
    } catch {
      throw new Error(
        `Lost connection to API Gateway at ${apiUrl} while polling job ${jobId}.`
      );
    }

    if (!response.ok) {
      const detail = await extractHttpError(response);
      throw new Error(`Failed to fetch job status: ${detail}`);
    }

    const job = (await response.json()) as JobStatusResponse;
    // Scale backend pipeline progress (0..100) into 5..85% so Figma rendering fills 85..100%
    const uiPercent = 5 + Math.round((Math.min(100, Math.max(0, job.progress)) / 100) * 80);
    setProgress(uiPercent, job.stage || `Status: ${job.status}`);

    if (job.status === "COMPLETED") {
      if (!job.result) {
        throw new Error("Backend completed the job without returning an IR document.");
      }
      return job.result;
    }

    if (job.status === "FAILED") {
      throw new Error(job.error || "Backend conversion job failed.");
    }

    await sleep(POLL_INTERVAL_MS);
  }
}

async function handleFileSelection(file: File | undefined): Promise<void> {
  if (!file) return;
  clearStatus();

  if (!ALLOWED_MIME_TYPES.has(file.type)) {
    uploadedFile = null;
    uploadedScreenshot = null;
    fileMeta.classList.remove("visible");
    setBusy(false);
    showError(
      `Unsupported file type "${file.type || "unknown"}". Please upload a PNG, JPG, or WebP image.`
    );
    return;
  }

  try {
    uploadedScreenshot = await loadImageFile(file);
    uploadedFile = file;
    const kb = Math.round(file.size / 1024);
    fileMeta.textContent = `Loaded: ${file.name} (${uploadedScreenshot.width}x${uploadedScreenshot.height}px, ${kb} KB)`;
    fileMeta.classList.add("visible");
    setBusy(false);
  } catch (error) {
    uploadedFile = null;
    uploadedScreenshot = null;
    fileMeta.classList.remove("visible");
    setBusy(false);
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

convertBtn.addEventListener("click", async () => {
  if (!uploadedFile || !uploadedScreenshot || isBusy) return;

  clearStatus();
  setBusy(true);
  const apiUrl = getNormalizedApiUrl();
  const modeLabel = getModeDisplayLabel(selectedMode);

  try {
    setProgress(2, `Uploading screenshot (${modeLabel}) to ${apiUrl}...`);
    const formData = new FormData();
    formData.append("file", uploadedFile, uploadedFile.name);
    formData.append("mode", selectedMode);

    let createResp: Response;
    try {
      createResp = await fetch(`${apiUrl}/v1/jobs`, {
        method: "POST",
        body: formData,
      });
    } catch {
      throw new Error(
        `Cannot reach API Gateway at ${apiUrl}. Make sure the backend is running.`
      );
    }

    if (!createResp.ok) {
      const detail = await extractHttpError(createResp);
      throw new Error(`Upload rejected by API Gateway: ${detail}`);
    }

    const created = (await createResp.json()) as JobCreateResponse;
    let irDoc: DesignDocument;

    if (created.status === "COMPLETED" && created.result) {
      setProgress(85, `Served from cache (${modeLabel})`);
      irDoc = created.result;
    } else if (created.status === "FAILED") {
      throw new Error("Conversion job failed immediately.");
    } else {
      setProgress(10, `Queued (${modeLabel})...`);
      irDoc = await pollJobUntilComplete(apiUrl, created.job_id);
    }

    setProgress(88, "Cropping image assets for Figma...");
    const images = await cropImageNodesFromScreenshot(
      irDoc,
      uploadedScreenshot.image
    );

    setProgress(90, "Sending IR to Figma renderer...");
    postToPlugin({
      type: "RENDER_IR",
      payload: {
        ir: irDoc,
        images,
        referenceImage: uploadedScreenshot.bytes,
      },
    });
  } catch (error) {
    setBusy(false);
    showError(
      error instanceof Error ? error.message : "Failed to convert screenshot."
    );
  }
});

mockIrBtn.addEventListener("click", async () => {
  if (isBusy) return;
  clearStatus();
  setBusy(true);

  try {
    setProgress(2, "Preparing Mock IR & cropping image assets...");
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
    setBusy(false);
    showError(
      error instanceof Error
        ? error.message
        : "Failed to prepare IR payload."
    );
  }
});

batchImportBtn.addEventListener("click", () => {
  if (isBusy) return;
  batchFileInput.value = "";
  batchFileInput.click();
});

batchFileInput.addEventListener("change", async () => {
  const files = Array.from(batchFileInput.files ?? []);
  if (files.length === 0 || isBusy) return;

  clearStatus();
  setBusy(true);
  try {
    setProgress(5, `Reading ${files.length} batch file(s)...`);
    const imageMap = new Map<string, File>();
    const jsonFiles: File[] = [];

    for (const file of files) {
      if (ALLOWED_MIME_TYPES.has(file.type) || /\.(png|jpe?g|webp)$/i.test(file.name)) {
        const stem = file.name.replace(/\.[^.]+$/, "").toLowerCase();
        imageMap.set(stem, file);
      } else if (file.name.toLowerCase().endsWith(".json")) {
        jsonFiles.push(file);
      }
    }

    const items: BatchRenderItem[] = [];
    for (const jf of jsonFiles) {
      const parsed = JSON.parse(await jf.text()) as Record<string, unknown>;
      // Support either a batch_manifest.json with embedded `documents` or individual `.ir.json` files
      if (Array.isArray(parsed.documents)) {
        for (const entry of parsed.documents as Array<Record<string, unknown>>) {
          const irDoc = (entry.ir ?? entry) as DesignDocument;
          const label = String(entry.stem ?? entry.name ?? "Screen");
          const matchedImgFile = imageMap.get(label.toLowerCase());
          let images: Record<string, Uint8Array> = {};
          let referenceImage: Uint8Array | undefined;
          if (matchedImgFile) {
            const loaded = await loadImageFile(matchedImgFile);
            images = await cropImageNodesFromScreenshot(irDoc, loaded.image);
            referenceImage = loaded.bytes;
          } else {
            images = await generatePlaceholderImages(irDoc);
          }
          items.push({ name: label, ir: irDoc, images, referenceImage });
        }
      } else if (parsed.root && parsed.canvas) {
        const irDoc = parsed as unknown as DesignDocument;
        const label = jf.name.replace(/\.ir\.json$/i, "").replace(/\.json$/i, "");
        const matchedImgFile = imageMap.get(label.toLowerCase());
        let images: Record<string, Uint8Array> = {};
        let referenceImage: Uint8Array | undefined;
        if (matchedImgFile) {
          const loaded = await loadImageFile(matchedImgFile);
          images = await cropImageNodesFromScreenshot(irDoc, loaded.image);
          referenceImage = loaded.bytes;
        } else {
          images = await generatePlaceholderImages(irDoc);
        }
        items.push({ name: label, ir: irDoc, images, referenceImage });
      }
    }

    if (items.length === 0) {
      throw new Error(
        "No valid .ir.json documents found. Select one or more .ir.json files (optionally alongside their matching screenshots)."
      );
    }

    setProgress(15, `Sending ${items.length} screen(s) to Figma...`);
    postToPlugin({
      type: "RENDER_BATCH",
      payload: { items, columns: 3, gapX: 160, gapY: 160 },
    });
  } catch (error) {
    setBusy(false);
    showError(
      error instanceof Error ? error.message : "Failed to import batch files."
    );
  }
});

window.onmessage = (event: MessageEvent<{ pluginMessage?: PluginToUIMessage }>) => {
  const msg = event.data?.pluginMessage;
  if (!msg) return;

  if (msg.type === "PROGRESS") {
    setProgress(msg.percent, msg.stage);
  } else if (msg.type === "COMPLETE") {
    setBusy(false);
    setProgress(100, "Complete");
    showSuccess(
      `Rendered ${msg.nodeCount} editable nodes in ${msg.durationMs}ms [${getModeDisplayLabel(selectedMode)}].`
    );
  } else if (msg.type === "ERROR") {
    setBusy(false);
    showError(msg.message, msg.details);
  }
};
