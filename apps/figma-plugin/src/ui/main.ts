import type { DesignDocument } from "@snapfigma/ir-schema";
import type { PluginToUIMessage, UIToPluginMessage } from "../shared/messages";
import {
  cropImageNodesFromScreenshot,
  generatePlaceholderImages,
  loadImageFile,
  type LoadedImage,
} from "./cropper";
import { createMockIRDocument } from "./mockIr";

const ALLOWED_MIME_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
const POLL_INTERVAL_MS = 500;

interface JobCreateResponse {
  job_id: string;
  status: "QUEUED" | "PROCESSING" | "VERIFYING" | "COMPLETED" | "FAILED";
  cached: boolean;
  image_hash: string;
  result?: DesignDocument | null;
}

interface JobStatusResponse {
  job_id: string;
  status: "QUEUED" | "PROCESSING" | "VERIFYING" | "COMPLETED" | "FAILED";
  progress: number;
  stage: string;
  cached: boolean;
  result?: DesignDocument | null;
  error?: string | null;
}

const apiUrlInput = document.getElementById("api-url-input") as HTMLInputElement;
const dropzone = document.getElementById("dropzone") as HTMLDivElement;
const fileInput = document.getElementById("file-input") as HTMLInputElement;
const fileMeta = document.getElementById("file-meta") as HTMLDivElement;
const convertBtn = document.getElementById("convert-btn") as HTMLButtonElement;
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

let uploadedFile: File | null = null;
let uploadedScreenshot: LoadedImage | null = null;
let isBusy = false;

function postToPlugin(message: UIToPluginMessage): void {
  parent.postMessage({ pluginMessage: message }, "*");
}

function setBusy(busy: boolean): void {
  isBusy = busy;
  mockIrBtn.disabled = busy;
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

  try {
    setProgress(2, `Uploading screenshot to ${apiUrl}...`);
    const formData = new FormData();
    formData.append("file", uploadedFile, uploadedFile.name);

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
      setProgress(85, "Served from SHA-256 cache");
      irDoc = created.result;
    } else if (created.status === "FAILED") {
      throw new Error("Conversion job failed immediately.");
    } else {
      setProgress(10, "Queued on API Gateway...");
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

window.onmessage = (event: MessageEvent<{ pluginMessage?: PluginToUIMessage }>) => {
  const msg = event.data?.pluginMessage;
  if (!msg) return;

  if (msg.type === "PROGRESS") {
    setProgress(msg.percent, msg.stage);
  } else if (msg.type === "COMPLETE") {
    setBusy(false);
    setProgress(100, "Complete");
    showSuccess(
      `Rendered ${msg.nodeCount} nodes in ${msg.durationMs}ms.`
    );
  } else if (msg.type === "ERROR") {
    setBusy(false);
    showError(msg.message, msg.details);
  }
};
