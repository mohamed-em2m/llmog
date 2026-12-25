export type EndpointMode = "local" | "external";
export type CategoryStrategy = "strict" | "hybrid" | "free";

export interface Preprocessing {
  enabled: boolean;
  short_edge: number;
  pad_square: boolean;
  contrast_method: string;
  gamma: number;
  denoise_method: string;
  sharpen: boolean;
  white_balance: boolean;
  grid_style: string;
  grid_step: number;
  grid_line_width: number;
  grid_font_size: number;
  grid_line_color: string;
  grid_line_color_custom: string;
  grid_text_color: string;
  grid_text_color_custom: string;
  grid_backing_color: string;
  grid_backing_color_custom: string;
  som_enabled: boolean;
  tiling_enabled: boolean;
  tile_size: number;
  tile_overlap: number;
  crop_verify_enabled: boolean;
  crop_padding: number;
  send_pixel_bounds: boolean;
  min_pixels: number;
  max_pixels: number;
  custom_resize_enabled: boolean;
  custom_resize_width: number;
  custom_resize_height: number;
}

export interface LocalServerSettings {
  preset: string;
  backend: string;
  model: string;
  port: number;
  host: string;
  thinking: boolean;
  mtp: boolean;
  ctx_size: number;
  parallel_slots: number;
  gpu_layers: number;
  kv_cache: string;
  batch_size: number;
  ubatch_size: number;
  image_min_tokens: number;
  image_max_tokens: number;
  disable_log: boolean;
  vllm_tp: number;
  vllm_gpu_util: number;
  vllm_max_seq: number;
}

export interface ExternalSettings {
  url: string;
  api_key: string;
  model: string;
}

export interface CategorySettings {
  strategy: CategoryStrategy;
  preset: string;
  classes: string;
  definitions: string;
}

export interface PipelineSettings {
  max_rounds: number;
  score_threshold: number;
  detector_temp: number;
  judge_temp: number;
  concurrency: number;
  customize_prompts: boolean;
  detector_template: string;
  judge_template: string;
  write_yolo_labels: boolean;
}

export interface DrawSettings {
  mode: CategoryStrategy;
  preset: string;
  classes: string;
  definitions: string;
  confidence: number;
  padding: number;
  request_mode: "sequential" | "parallel" | "batched";
}

export interface RealtimeSettings {
  mode: CategoryStrategy;
  preset: string;
  classes: string;
  definitions: string;
  tracker: string;
  same_window: boolean;
  motion_gate: boolean;
  motion_sensitivity: number;
  stale_refresh: number;
  detector_temp: number;
  sample_interval: number;
}

export interface PromptsSettings {
  customize: boolean;
  detector_template: string;
  judge_template: string;
}

export interface DatasetCredentialsSettings {
  kaggle_username: string;
  kaggle_key: string;
  hf_token: string;
  roboflow_api_key: string;
}

export type DatasetProvider =
  | "auto"
  | "path"
  | "url"
  | "kaggle"
  | "huggingface"
  | "roboflow";

export interface DatasetProviderStatus {
  configured: boolean;
  username_configured?: boolean;
  token_configured?: boolean;
  auth_mode?: string;
}

export interface DatasetProvidersMeta {
  kaggle: DatasetProviderStatus;
  huggingface: DatasetProviderStatus;
  roboflow: DatasetProviderStatus;
  roboflow_formats: string[];
}

export interface Settings {
  endpoint_mode: EndpointMode;
  external: ExternalSettings;
  local: LocalServerSettings;
  categories: CategorySettings;
  pipeline: PipelineSettings;
  draw: DrawSettings;
  realtime: RealtimeSettings;
  preprocessing: Preprocessing;
  prompts: PromptsSettings;
  datasets: DatasetCredentialsSettings;
}

export interface Meta {
  app_name: string;
  model_presets: string[];
  category_presets: Record<string, { classes: string; defs: string }>;
  tracker_algorithms: string[];
  defaults: Settings;
  prompt_defaults: { detector: string; judge: string };
  server_backends: { label: string; value: string }[];
  kv_cache_types: string[];
  grid_styles: string[];
  contrast_methods: string[];
  denoise_methods: string[];
  limits: {
    max_upload_mb: number;
    max_batch_images: number;
    max_image_edge: number;
    max_import_mb: number;
    max_import_files: number;
    allow_local_import: boolean;
  };
  dataset_providers: DatasetProvidersMeta;
  sample_image_url: string;
  public_url?: string;
}

export interface UploadItem {
  id: string;
  name: string;
  width: number;
  height: number;
  url: string;
  thumb_url: string;
  source?: { type?: string; [key: string]: unknown };
}

export interface ImportSkipped {
  name: string;
  reason: string;
}

export interface DatasetImportResult {
  items: UploadItem[];
  imported: number;
  skipped: ImportSkipped[];
  skipped_count: number;
  total_scanned: number;
  truncated: boolean;
  source: string;
  source_type: string;
  provider?: string;
  limit: number;
}

export interface Annotation {
  bbox: { x: number; y: number; width: number; height: number };
  label: string;
  color?: string;
  score?: number;
}

export interface BatchImageState {
  stem: string;
  state: string;
  rounds_done: number;
  score: number | null;
  detail?: string;
}

export interface BatchRun {
  id: string;
  batch_id?: string;
  status: "queued" | "running" | "done" | "cancelled" | "error";
  message: string;
  label?: string;
  total: number;
  planned?: number;
  done: number;
  failed: number;
  running: number;
  stems?: string[];
  images?: BatchImageState[];
  zip_available?: boolean;
  logs?: string;
  error?: string | null;
  started_at?: number;
  finished_at?: number | null;
  source?: string;
  events?: { type: string; ts: number; [key: string]: unknown }[];
}

export interface RoundInfo {
  round: number;
  score: number;
  feedback: string;
  raw_text?: string;
  parse_error?: string | null;
  detections?: unknown[];
  detections_count?: number;
}

export interface ImageDetail {
  stem: string;
  width: number;
  height: number;
  annotations: Annotation[];
  detections_count: number;
  selected_round: number | null;
  rounds: RoundInfo[];
  status: BatchImageState;
  image_url: string;
}

export interface ClassifyRow {
  index: number;
  class: string;
  is_new: boolean;
  confidence: number;
  low_confidence: boolean;
  reasoning: string;
  error: boolean;
  region?: { x1: number; y1: number; x2: number; y2: number };
}

export interface ClassifyResult {
  status: string;
  annotations: Annotation[];
  rows: ClassifyRow[];
  yolo: string;
  class_map: Record<string, number>;
  regions: { x1: number; y1: number; x2: number; y2: number }[];
  width: number;
  height: number;
  discovered_classes: string[];
}

export interface VideoJob {
  id: string;
  status: string;
  message: string;
  progress: number;
  frame_count: number;
  frames: string[];
  last_image: string | null;
  last_annotations: Annotation[];
  error?: string | null;
}

export interface ServerStatus {
  running: boolean;
  healthy: boolean;
  pid: number | null;
  port: number | null;
  host: string | null;
  url: string | null;
  model: string | null;
  uptime_s: number;
  health_latency_ms: number | null;
  log_lines: number;
  start?: { phase: string; starting: boolean; messages: { ts: number; text: string }[]; error: string | null };
}
