import type {
  BatchRun,
  ClassifyResult,
  DatasetImportResult,
  DatasetProvider,
  FolderSourceSummary,
  ImageDetail,
  ManagedDataset,
  Meta,
  ReclassRunPayload,
  ServerStatus,
  Settings,
  UploadItem,
  VideoJob,
  YoloDataset,
  YoloDatasetImportPayload,
} from "./types";

const TOKEN_KEY = "llmog.web.token";

export class ApiError extends Error {
  status: number;
  code?: string;
  constructor(status: number, message: string, code?: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export function getStoredToken(): string {
  try {
    return localStorage.getItem(TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

export function setStoredToken(token: string): void {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* ignore */
  }
}

export function withToken(url: string): string {
  const token = getStoredToken();
  if (!token) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}token=${encodeURIComponent(token)}`;
}

async function parseError(res: Response): Promise<ApiError> {
  let message = res.statusText || `HTTP ${res.status}`;
  let code: string | undefined;
  try {
    const data = await res.json();
    message = data.detail || data.message || message;
    code = data.code;
  } catch {
    /* ignore */
  }
  return new ApiError(res.status, message, code);
}

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers || {});
  const token = getStoredToken();
  if (token) headers.set("X-API-Token", token);
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(path, { ...init, headers, credentials: "include" });
  if (!res.ok) throw await parseError(res);
  if (res.status === 204) return undefined as T;
  const type = res.headers.get("content-type") || "";
  if (type.includes("application/json")) return (await res.json()) as T;
  return (await res.text()) as unknown as T;
}

export function apiGet<T>(path: string): Promise<T> {
  return api<T>(path);
}

export function apiPost<T>(path: string, body?: unknown): Promise<T> {
  return api<T>(path, {
    method: "POST",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

export function apiPut<T>(path: string, body: unknown): Promise<T> {
  return api<T>(path, { method: "PUT", body: JSON.stringify(body) });
}

export function apiDelete<T>(path: string): Promise<T> {
  return api<T>(path, { method: "DELETE" });
}

// ── Auth ──────────────────────────────────────────────────────────────────
export async function authSession(): Promise<{
  required: boolean;
  authenticated: boolean;
}> {
  return apiGet("/api/auth/session");
}

export async function login(token: string): Promise<void> {
  await apiPost("/api/auth/login", { token });
  setStoredToken(token);
}

export async function logout(): Promise<void> {
  try {
    await apiPost("/api/auth/logout");
  } finally {
    setStoredToken("");
  }
}

// ── Metadata / settings ───────────────────────────────────────────────────
export const getMeta = () => apiGet<Meta>("/api/meta");
export const getTunnel = () =>
  apiGet<{ url: string; provider: string }>("/api/tunnel");
export const getSettings = () => apiGet<Settings>("/api/settings");
export const saveSettings = (patch: Partial<Settings>) =>
  apiPut<Settings>("/api/settings", patch);
export const testEndpoint = (
  url: string,
  apiKey: string,
  model: string,
  mode: "external" | "decisions" = "external",
) =>
  apiPost<{
    ok: boolean;
    message: string;
    models?: string[];
    model_available?: boolean;
    box_support?: boolean;
    status?: number;
  }>("/api/settings/test-endpoint", { url, api_key: apiKey, model, mode });

// ── Server ────────────────────────────────────────────────────────────────
export const getServerStatus = () => apiGet<ServerStatus>("/api/server/status");
export const getServerLogs = (limit = 3000) =>
  apiGet<{ logs: string; line_count: number; status: ServerStatus }>(
    `/api/server/logs?limit=${limit}`,
  );
export const clearServerLogs = () => apiDelete<{ ok: boolean; message: string }>("/api/server/logs");
export const startServer = (body: Record<string, unknown>) =>
  apiPost<{ ok: boolean; message: string }>("/api/server/start", body);
export const stopServer = () =>
  apiPost<{ ok: boolean; message: string }>("/api/server/stop");

// ── Uploads ───────────────────────────────────────────────────────────────
export async function uploadImages(files: File[]): Promise<UploadItem[]> {
  const form = new FormData();
  files.forEach((file) => {
    const relative = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
    form.append("files", file, relative || file.name || "image");
  });
  const res = await api<{ items: UploadItem[] }>("/api/uploads", {
    method: "POST",
    body: form,
  });
  return res.items;
}

export const listUploads = () => apiGet<{ items: UploadItem[] }>("/api/uploads");
export const deleteUpload = (id: string) =>
  apiDelete<{ ok: boolean }>(`/api/uploads/${id}`);

export interface DatasetImportPayload {
  source: string;
  source_type?: "auto" | "path" | "url";
  provider?: DatasetProvider;
  recursive?: boolean;
  max_items?: number;
  version?: string;
  format?: string;
  revision?: string;
  subpath?: string;
  token?: string;
  username?: string;
  save_credentials?: boolean;
}

export const importDataset = (body: DatasetImportPayload) =>
  apiPost<DatasetImportResult>("/api/datasets/import", body);

export async function importDatasetArchive(file: File): Promise<DatasetImportResult> {
  const form = new FormData();
  form.append("file", file, file.name || "archive");
  return api<DatasetImportResult>("/api/datasets/import-upload", {
    method: "POST",
    body: form,
  });
}

// ── Transient folder validation ──────────────────────────────────────────
export const validateFolderSource = (body: {
  task: "free_annotation" | "reclassification";
  path: string;
  image_extensions?: string;
}) =>
  apiPost<{ source: FolderSourceSummary }>("/api/datasets/folder/validate", body);

// ── Managed image datasets (free annotation) ─────────────────────────────
export const importImageDataset = (body: DatasetImportPayload) =>
  apiPost<{ dataset: ManagedDataset }>("/api/datasets/images/import", body);

export async function uploadImageDataset(
  file: File,
  maxItems?: number,
): Promise<ManagedDataset> {
  const form = new FormData();
  form.append("file", file, file.name || "images.zip");
  if (maxItems) form.append("max_items", String(maxItems));
  const res = await api<{ dataset: ManagedDataset }>("/api/datasets/images/upload", {
    method: "POST",
    body: form,
  });
  return res.dataset;
}

export const listImageDatasets = () =>
  apiGet<{ datasets: ManagedDataset[] }>("/api/datasets/images");
export const validateImageDataset = (id: string) =>
  apiPost<{ dataset: ManagedDataset }>(
    `/api/datasets/images/${encodeURIComponent(id)}/validate`,
  );
export const deleteImageDataset = (id: string) =>
  apiDelete<{ ok: boolean }>(`/api/datasets/images/${encodeURIComponent(id)}`);

// ── YOLO datasets (reclassification) ──────────────────────────────────────
export const importYoloDataset = (body: YoloDatasetImportPayload) =>
  apiPost<{ dataset: ManagedDataset }>("/api/datasets/yolo/import", body);

export async function uploadYoloDataset(
  file: File,
  imageExtensions = ".jpg,.jpeg,.png",
): Promise<ManagedDataset> {
  const form = new FormData();
  form.append("file", file, file.name || "dataset.zip");
  form.append("image_extensions", imageExtensions);
  const res = await api<{ dataset: ManagedDataset }>("/api/datasets/yolo/upload", {
    method: "POST",
    body: form,
  });
  return res.dataset;
}

export const listYoloDatasets = () =>
  apiGet<{ datasets: ManagedDataset[] }>("/api/datasets/yolo");
export const validateYoloDataset = (id: string) =>
  apiPost<{ dataset: ManagedDataset }>(
    `/api/datasets/yolo/${encodeURIComponent(id)}/validate`,
  );
export const deleteYoloDataset = (id: string) =>
  apiDelete<{ ok: boolean }>(`/api/datasets/yolo/${encodeURIComponent(id)}`);

// ── Batch ─────────────────────────────────────────────────────────────────
export const listRuns = () => apiGet<{ runs: BatchRun[] }>("/api/batch/runs");
export const getRun = (id: string) => apiGet<BatchRun>(`/api/batch/runs/${id}`);
export const startBatch = (body: unknown) =>
  apiPost<{ run: BatchRun }>("/api/batch/runs", body);
export const startReclass = (body: ReclassRunPayload) =>
  apiPost<{ run: BatchRun }>("/api/batch/runs/reclass", body);
export const cancelBatch = (id: string) =>
  apiPost<{ ok: boolean; message: string }>(`/api/batch/runs/${id}/cancel`);
export const getImageDetail = (runId: string, stem: string, round = "best") =>
  apiGet<ImageDetail>(
    `/api/batch/runs/${runId}/images/${encodeURIComponent(stem)}?round=${encodeURIComponent(round)}`,
  );

export interface BatchBoxOverlay {
  label: string;
  score: number | null;
  /** [x, y, width, height], normalized 0–1 against image dimensions. */
  bbox: [number, number, number, number];
}

export const getRunBoxes = (runId: string) =>
  apiGet<{ boxes: Record<string, BatchBoxOverlay[]> }>(
    `/api/batch/runs/${encodeURIComponent(runId)}/boxes`,
  );

export function batchImageUrl(
  runId: string,
  stem: string,
  opts: { maxEdge?: number; round?: string; grid?: boolean; cacheKey?: string | number } = {},
): string {
  const params = new URLSearchParams();
  if (opts.maxEdge) params.set("max_edge", String(opts.maxEdge));
  if (opts.round) params.set("round", opts.round);
  if (opts.grid) params.set("grid", "true");
  if (opts.cacheKey !== undefined) params.set("v", String(opts.cacheKey));
  const query = params.toString();
  return `/api/batch/runs/${encodeURIComponent(runId)}/images/${encodeURIComponent(stem)}/source${
    query ? `?${query}` : ""
  }`;
}

// ── Classify ──────────────────────────────────────────────────────────────
export const classifyImages = (body: {
  upload_ids: string[];
  classes: string;
  definitions?: string;
  class_mode: "strict" | "hybrid" | "free";
  classification_mode: "single" | "multi" | "top_k";
  top_k?: number;
  multi_threshold?: number;
  include_none?: boolean;
}) =>
  api<import("./types").ImageClassifyResponse>("/api/classify/images", {
    method: "POST",
    body: JSON.stringify(body),
  });

export const classifyRegions = (body: {
  image_base64: string;
  regions: { x1: number; y1: number; x2: number; y2: number }[];
  classes: string;
  definitions: string;
  mode: string;
  confidence: number;
  padding: number;
  request_mode: string;
}) => apiPost<ClassifyResult>("/api/classify/regions", body);

// ── Realtime video ────────────────────────────────────────────────────────
export async function uploadVideo(file: File, config: unknown): Promise<VideoJob> {
  const form = new FormData();
  form.append("file", file, file.name);
  form.append("config_json", JSON.stringify(config));
  const res = await api<{ job: VideoJob }>("/api/realtime/video", {
    method: "POST",
    body: form,
  });
  return res.job;
}
export const getVideoJob = (id: string) =>
  apiGet<VideoJob>(`/api/realtime/video/${id}`);

// ── SSE ───────────────────────────────────────────────────────────────────
export function subscribeSse<T = unknown>(
  path: string,
  onMessage: (data: T) => void,
  onError?: (err: Event) => void,
): () => void {
  const source = new EventSource(withToken(path), { withCredentials: true });
  source.onmessage = (event) => {
    try {
      onMessage(JSON.parse(event.data) as T);
    } catch {
      /* ignore malformed */
    }
  };
  source.onerror = (err) => onError?.(err);
  return () => source.close();
}

// ── WebSocket ─────────────────────────────────────────────────────────────
export function openRealtimeSocket(): WebSocket {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const url = `${proto}//${window.location.host}/api/realtime/stream`;
  const token = getStoredToken();
  return new WebSocket(withToken(url) + (token ? "" : ""));
}
