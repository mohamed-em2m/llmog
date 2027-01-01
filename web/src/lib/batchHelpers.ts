import type { BatchRun, BatchTask, PipelineSettings, Preprocessing } from "./types";
import type { DataSourceMode } from "../components/DataSourceCard";
import { parseClasses, type CategoryValue } from "../components/CategoryPanel";

export const BATCH_STATE_KEY = "llmog.batch.state";

export interface PersistedBatchState {
  task?: BatchTask;
  sourceModes?: Partial<Record<BatchTask, DataSourceMode>>;
  folderPaths?: Partial<Record<BatchTask, string>>;
  selectedSplit?: string;
  imageDatasetId?: string | null;
  yoloDatasetId?: string | null;
}

export function readPersistedBatchState(): PersistedBatchState {
  try {
    const raw = sessionStorage.getItem(BATCH_STATE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as PersistedBatchState;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

export function upsertRun(list: BatchRun[], run: BatchRun): BatchRun[] {
  const index = list.findIndex((item) => item.id === run.id);
  if (index === -1) return [{ ...run, source: run.source || "live" }, ...list];
  const next = list.slice();
  next[index] = { ...list[index], ...run };
  return next;
}

export function isLiveRun(run: BatchRun): boolean {
  return run.status === "queued" || run.status === "running";
}

export function shortTaskLabel(task?: string): string {
  return task === "reclassification" ? "Reclass" : "Annotate";
}

export function categorySummary(category: CategoryValue): string {
  const classes = parseClasses(category.classes);
  const parts = [category.strategy.charAt(0).toUpperCase() + category.strategy.slice(1)];
  if (category.preset && category.preset !== "Custom / Blank") parts.push(category.preset);
  if (category.strategy === "free") {
    parts.push(classes.length ? "domain hint" : "open vocabulary");
  } else {
    parts.push(classes.length ? `${classes.length} class(es)` : "no classes");
  }
  return parts.join(" · ");
}

export function pipelineSummary(pipeline: PipelineSettings): string {
  const parts = [`${pipeline.max_rounds} round${pipeline.max_rounds === 1 ? "" : "s"}`];
  if (pipeline.max_rounds > 1) parts.push(`score ≥ ${pipeline.score_threshold}`);
  parts.push(`${pipeline.concurrency} worker${pipeline.concurrency === 1 ? "" : "s"}`);
  if (pipeline.write_yolo_labels) parts.push("YOLO labels");
  return parts.join(" · ");
}

export function prepSummary(prep: Preprocessing): string {
  if (!prep.enabled) return "Off · model receives original image";
  const parts = [`${prep.short_edge}px edge`];
  if (prep.contrast_method && prep.contrast_method !== "none") parts.push(prep.contrast_method);
  if (prep.som_enabled) parts.push("SoM");
  if (prep.tiling_enabled) parts.push("tiled");
  if (prep.pad_square) parts.push("square");
  if (prep.crop_verify_enabled) parts.push("crop verify");
  return parts.join(" · ");
}
