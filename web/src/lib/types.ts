export type EndpointMode = "local" | "external" | "decisions";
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
  grid_coords: "numeric" | "cell" | string;
  grid_cells: number;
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

export interface DecisionsSettings {
  base_url: string;
  api_key: string;
  model: string;
  min_confidence: number;
  box_min_confidence: number;
  existence_threshold: number;
  timeout: number;
  retries: number;
  max_instances: number;
  coord_mode: "box" | "grid" | string;
  grid_cells: number;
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
  decisions: DecisionsSettings;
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

export type BatchTask = "free_annotation" | "reclassification";

export interface ReclassStats {
  images_total: number;
  images_done: number;
  images_skipped_no_label: number;
  images_skipped_resume: number;
  images_failed_read: number;
  images_failed_server: number;
  images_failed_unclassified: number;
  boxes_seen: number;
  boxes_malformed_line: number;
  boxes_empty_crop: number;
  boxes_dry_run: number;
  boxes_model_call_failed: number;
  boxes_bad_response: number;
  boxes_classified: number;
  boxes_low_confidence: number;
  boxes_dropped_none: number;
  boxes_skipped_small: number;
  boxes_kept_small: number;
  boxes_dropped_small: number;
  images_skipped_all_small: number;
  classes_discovered: string[];
  elapsed_s: number;
}

export interface YoloDatasetSplit {
  name: string;
  eligible_images: number;
  total_label_files: number;
  total_boxes: number;
}

export type DatasetKind = "images" | "yolo";

export interface ManagedDataset {
  id: string;
  kind: DatasetKind;
  name: string;
  source_type: "path" | "url" | "archive" | string;
  source: string;
  root_path: string;
  yaml_path: string;
  image_extensions: string;
  created_at: number;
  validated_at: number;
  eligible_images: number;
  total_boxes: number;
  total_label_files: number;
  classes: string[];
  splits: YoloDatasetSplit[];
}

export type YoloDataset = ManagedDataset;

export interface FolderSourceSummary {
  task: BatchTask;
  path: string;
  name: string;
  eligible_images: number;
  total_boxes: number;
  total_label_files: number;
  classes: string[];
  splits: YoloDatasetSplit[];
  yaml_path?: string;
  image_extensions?: string;
  skipped_invalid?: number;
  skipped_symlink?: number;
}

export interface YoloDatasetImportPayload {
  source: string;
  source_type?: "auto" | "path" | "url";
  provider?: "auto" | "path" | "url";
  image_extensions?: string;
}

export interface ReclassSettings {
  class_mode: CategoryStrategy;
  categories: string;
  definitions: string;
  init_class_map: boolean;
  conf_threshold: number;
  max_workers: number;
  height: number;
  width: number;
  image_size: number | null;
  crop_padding_pct: number;
  recls_context: "crop" | "full_som";
  crop_resize_ratio: number | null;
  min_box_size: number;
  small_box_action: "keep" | "drop";
  drop_small_images: boolean;
  drop_none: boolean;
  none_labels: string;
  num_samples: number | null;
  shuffle: boolean;
  seed: number;
  start_index: number | null;
  end_index: number | null;
  max_consecutive_failures: number;
  abort_on_server_down: boolean;
}

export interface ReclassRunPayload extends ReclassSettings {
  dataset_id?: string;
  folder_path?: string;
  split?: string;
  label?: string;
}

export interface BatchRun {
  id: string;
  batch_id?: string;
  task?: BatchTask;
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
  stats?: ReclassStats;
  class_map?: Record<string, number>;
  files?: string[];
  files_count?: number;
  zip_available?: boolean;
  zip_filename?: string;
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

export interface ImageClassifyPrediction {
  class: string;
  confidence: number;
  reasoning?: string;
}

export interface ImageClassifyResult {
  id: string;
  name: string;
  url: string;
  thumb_url: string;
  predictions: ImageClassifyPrediction[];
  error: string | null;
}

export interface ImageClassifyResponse {
  status: string;
  model: string;
  mode: string;
  classification_mode: string;
  results: ImageClassifyResult[];
}
