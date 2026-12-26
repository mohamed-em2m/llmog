import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement, type ReactNode } from "react";
import {
  CheckCircle2,
  CircleDashed,
  Copy,
  FileDown,
  Layers,
  MoreHorizontal,
  Play,
  RefreshCw,
  ScanEye,
  Settings2,
  Square,
  XCircle,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import {
  cancelBatch,
  deleteUpload,
  getImageDetail,
  getRun,
  importDataset,
  importDatasetArchive,
  listRuns,
  listUploads,
  listYoloDatasets,
  startBatch,
  startReclass,
  subscribeSse,
  uploadImages,
  withToken,
} from "../lib/api";
import type {
  BatchRun,
  BatchTask,
  CategoryStrategy,
  DatasetImportResult,
  ImageDetail,
  PipelineSettings,
  Preprocessing,
  ReclassSettings,
  UploadItem,
  YoloDataset,
} from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import {
  ImageGallery,
  type DatasetImportInput,
  type ImportNote,
} from "../components/ImageGallery";
import { PipelinePanel } from "../components/PipelinePanel";
import { PreprocessingPanel } from "../components/PreprocessingPanel";
import { DetectionViewer } from "../components/DetectionViewer";
import {
  DEFAULT_RECLASS_SETTINGS,
  ReclassSettingsPanel,
} from "../components/ReclassSettingsPanel";
import { ReclassResults } from "../components/ReclassResults";
import { DatasetCard, YoloDatasetCard } from "../components/DatasetCard";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Collapsible,
  Drawer,
  EmptyState,
  PageHeader,
  ProgressBar,
  Segmented,
  Select,
  Spinner,
  Toggle,
} from "../components/ui";
import { copyText, cx } from "../lib/format";

type StateTone = "queued" | "running" | "done" | "error" | "cancelled";

const STATE_META: Record<string, { label: string; tone: string; icon: ReactElement }> = {
  queued: { label: "Queued", tone: "neutral", icon: <CircleDashed size={13} /> },
  running: { label: "Processing", tone: "warn", icon: <RefreshCw size={13} className="animate-spin" /> },
  done: { label: "Done", tone: "ok", icon: <CheckCircle2 size={13} /> },
  error: { label: "Failed", tone: "danger", icon: <XCircle size={13} /> },
  cancelled: { label: "Cancelled", tone: "danger", icon: <Square size={13} /> },
  unknown: { label: "Unknown", tone: "neutral", icon: <CircleDashed size={13} /> },
};

function stateMeta(state?: string) {
  return STATE_META[state || "queued"] || STATE_META.unknown;
}

function OverflowMenu({
  items,
}: {
  items: { label: string; icon?: ReactNode; onClick: () => void; disabled?: boolean }[];
}) {
  const ref = useRef<HTMLDetailsElement>(null);
  return (
    <details ref={ref} className="relative">
      <summary
        className="flex h-8 w-8 cursor-pointer list-none items-center justify-center rounded-lg border transition-colors [&::-webkit-details-marker]:hidden hover:bg-[var(--surface-3)]"
        style={{ borderColor: "var(--border)", background: "var(--surface-2)", color: "var(--text)" }}
        aria-label="More actions"
        title="More actions"
      >
        <MoreHorizontal size={15} />
      </summary>
      <div
        className="absolute right-0 top-10 z-20 w-52 overflow-hidden rounded-xl border p-1 shadow-lg"
        style={{ borderColor: "var(--border)", background: "var(--surface)" }}
      >
        {items.map((item) => (
          <button
            key={item.label}
            type="button"
            disabled={item.disabled}
            onClick={() => {
              ref.current?.removeAttribute("open");
              item.onClick();
            }}
            className="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs font-semibold transition-colors hover:bg-[var(--surface-3)] disabled:cursor-not-allowed disabled:opacity-40"
            style={{ color: "var(--text)" }}
          >
            {item.icon}
            {item.label}
          </button>
        ))}
      </div>
    </details>
  );
}


const ARCHIVE_RE = /\.(zip|tar|tgz|tar\.gz|tar\.bz2|tbz2)$/i;
const IMAGE_RE = /\.(jpe?g|png|webp|bmp|tiff?|gif)$/i;

function upsertRun(list: BatchRun[], run: BatchRun): BatchRun[] {
  const index = list.findIndex((item) => item.id === run.id);
  if (index === -1) return [{ ...run, source: run.source || "live" }, ...list];
  const next = list.slice();
  next[index] = { ...list[index], ...run };
  return next;
}

function summarizeImport(result: DatasetImportResult): string {
  const parts = [`${result.imported} imported`];
  if (result.skipped_count) {
    const first = result.skipped[0];
    parts.push(
      `${result.skipped_count} skipped${first ? ` (${first.name}: ${first.reason})` : ""}`,
    );
  }
  if (result.truncated) parts.push(`limit ${result.limit} reached`);
  return parts.join(" · ");
}

function shortSource(source: string): string {
  const trimmed = source.trim();
  return trimmed.length > 64 ? `${trimmed.slice(0, 61)}…` : trimmed;
}

function andActive(run: BatchRun): boolean {
  return run.status === "queued" || run.status === "running";
}

function shortTaskLabel(task?: string): string {
  return task === "reclassification" ? "Reclass" : "Annotate";
}

function categorySummary(category: CategoryValue): string {
  const classes = category.classes
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
  const parts = [
    category.strategy.charAt(0).toUpperCase() + category.strategy.slice(1),
  ];
  if (category.preset && category.preset !== "Custom / Blank") {
    parts.push(category.preset);
  }
  if (category.strategy === "free") {
    parts.push(classes.length ? "domain hint" : "open vocabulary");
  } else {
    parts.push(classes.length ? `${classes.length} class(es)` : "no classes");
  }
  return parts.join(" · ");
}

function pipelineSummary(pipeline: PipelineSettings): string {
  const parts = [
    `${pipeline.max_rounds} round${pipeline.max_rounds === 1 ? "" : "s"}`,
  ];
  if (pipeline.max_rounds > 1) {
    parts.push(`score ≥ ${pipeline.score_threshold}`);
  }
  parts.push(
    `${pipeline.concurrency} worker${pipeline.concurrency === 1 ? "" : "s"}`,
  );
  if (pipeline.write_yolo_labels) parts.push("YOLO labels");
  return parts.join(" · ");
}

function prepSummary(prep: Preprocessing): string {
  if (!prep.enabled) return "Off · model receives original image";
  const parts = [`${prep.short_edge}px edge`];
  if (prep.contrast_method && prep.contrast_method !== "none") {
    parts.push(prep.contrast_method);
  }
  if (prep.som_enabled) parts.push("SoM");
  if (prep.tiling_enabled) parts.push("tiled");
  if (prep.pad_square) parts.push("square");
  if (prep.crop_verify_enabled) parts.push("crop verify");
  return parts.join(" · ");
}

export function BatchPage() {
  const { settings, meta, updateSettings, reloadSettings, toast } = useApp();

  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [uploading, setUploading] = useState(false);
  const [importing, setImporting] = useState(false);
  const [importNote, setImportNote] = useState<ImportNote | null>(null);

  const [task, setTask] = useState<BatchTask>("free_annotation");
  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [pipeline, setPipeline] = useState<PipelineSettings | null>(null);
  const [prep, setPrep] = useState<Preprocessing | null>(null);

  const [reclassSettings, setReclassSettings] = useState<ReclassSettings>({
    ...DEFAULT_RECLASS_SETTINGS,
  });
  const [yoloDatasets, setYoloDatasets] = useState<YoloDataset[]>([]);
  const [activeDataset, setActiveDataset] = useState<YoloDataset | null>(null);
  const [selectedSplit, setSelectedSplit] = useState<string>("all");

  const [run, setRun] = useState<BatchRun | null>(null);
  const [history, setHistory] = useState<BatchRun[]>([]);
  const [starting, setStarting] = useState(false);

  const [activeStem, setActiveStem] = useState<string | null>(null);
  const [detail, setDetail] = useState<ImageDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [roundSel, setRoundSel] = useState<string>("best");
  const [detailOpen, setDetailOpen] = useState(false);
  const [showGrid, setShowGrid] = useState(true);

  const detailStemRef = useRef<string | null>(null);
  detailStemRef.current = activeStem;
  const followLiveRef = useRef(true);

  const refreshRuns = useCallback(async () => {
    try {
      const res = await listRuns();
      const runs = res.runs;
      setHistory(runs);
      setRun((prev) => {
        const active = runs.find((item) => item.status === "running");
        const queued = runs
          .filter((item) => item.status === "queued")
          .sort((a, b) => (a.started_at || 0) - (b.started_at || 0));
        if (followLiveRef.current) {
          if (active) return active;
          if (queued.length) return queued[0];
        }
        if (prev) {
          const updated = runs.find((item) => item.id === prev.id);
          return updated ? { ...prev, ...updated } : prev;
        }
        return active || queued[0] || null;
      });
      return runs;
    } catch {
      return null;
    }
  }, []);

  useEffect(() => {
    if (!settings) return;
    setCategory((prev) => prev || { ...settings.categories });
    setPipeline((prev) => prev || { ...settings.pipeline });
    setPrep((prev) => prev || { ...settings.preprocessing });
  }, [settings]);

  useEffect(() => {
    void listUploads()
      .then((res) => setUploads(res.items))
      .catch(() => undefined);
    void listYoloDatasets()
      .then((res) => {
        setYoloDatasets(res.datasets);
        setActiveDataset((prev) => {
          if (prev) {
            return (
              res.datasets.find((item) => item.id === prev.id) ?? prev
            );
          }
          return res.datasets[0] ?? null;
        });
      })
      .catch(() => undefined);
    void refreshRuns();
  }, [refreshRuns]);

  const activeJob = useMemo(
    () => history.find((item) => item.status === "running") || null,
    [history],
  );
  const queuedJobs = useMemo(
    () =>
      history
        .filter((item) => item.status === "queued")
        .sort((a, b) => (a.started_at || 0) - (b.started_at || 0)),
    [history],
  );
  const hasLive = Boolean(activeJob || queuedJobs.length);
  const watchId =
    activeJob?.id ||
    queuedJobs[0]?.id ||
    (run && (run.status === "queued" || run.status === "running") ? run.id : null);

  useEffect(() => {
    if (!hasLive) return;
    const timer = window.setInterval(() => {
      void refreshRuns();
    }, 1800);
    return () => window.clearInterval(timer);
  }, [hasLive, refreshRuns]);

  useEffect(() => {
    if (!watchId) return;
    let stop: (() => void) | null = null;
    stop = subscribeSse<BatchRun>(
      `/api/batch/runs/${watchId}/events`,
      (snap) => {
        const terminal =
          snap.status === "done" || snap.status === "error" || snap.status === "cancelled";
        setHistory((prev) => upsertRun(prev, snap));
        setRun((prev) => {
          if (prev?.id === snap.id) return { ...prev, ...snap };
          if (!prev) return snap;
          return prev;
        });
        if (terminal) {
          stop?.();
          if (snap.status === "done") {
            toast(
              snap.task === "reclassification"
                ? "Reclassification complete."
                : "Batch complete.",
              "success",
            );
          } else if (snap.status === "error") {
            toast(snap.error || "Batch failed.", "error");
          } else {
            toast("Batch cancelled.", "info");
          }
          window.setTimeout(() => {
            void refreshRuns();
          }, 200);
        }
      },
      () => undefined,
    );
    return () => stop?.();
  }, [watchId, refreshRuns, toast]);

  // Refresh the open detail when its image finishes.
  useEffect(() => {
    if (!run || !activeStem) return;
    const info = run.images?.find((img) => img.stem === activeStem);
    if (info?.state === "done") {
      void loadDetail(run.id, activeStem, roundSel, false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run?.done, run?.status, run?.id]);

  // Reset the open image detail whenever the visible run changes.
  useEffect(() => {
    setDetail(null);
    setDetailOpen(false);
    setActiveStem(null);
  }, [run?.id]);

  const loadDetail = useCallback(
    async (id: string, stem: string, round: string, showDrawer: boolean) => {
      setDetailLoading(true);
      try {
        const result = await getImageDetail(id, stem, round);
        setDetail(result);
        if (showDrawer) setDetailOpen(true);
      } catch (err) {
        toast(err instanceof Error ? err.message : "Could not load image detail.", "error");
      } finally {
        setDetailLoading(false);
      }
    },
    [toast],
  );

  const openStem = (stem: string) => {
    setActiveStem(stem);
    setRoundSel("best");
    if (run) void loadDetail(run.id, stem, "best", true);
  };

  const changeRound = (round: string) => {
    setRoundSel(round);
    if (run && activeStem) void loadDetail(run.id, activeStem, round, true);
  };

  const selectedRoundInfo = useMemo(
    () => detail?.rounds.find((r) => r.round === detail.selected_round) ?? null,
    [detail],
  );

  const copyDetectionsJson = () => {
    if (!selectedRoundInfo) return;
    void copyText(JSON.stringify(selectedRoundInfo.detections || [], null, 2)).then((ok) =>
      toast(ok ? "Detections JSON copied." : "Copy blocked.", ok ? "success" : "error"),
    );
  };

  const copyRawOutput = () => {
    if (!selectedRoundInfo) return;
    void copyText(selectedRoundInfo.raw_text || "").then((ok) =>
      toast(ok ? "Raw output copied." : "Copy blocked.", ok ? "success" : "error"),
    );
  };

  const addItems = useCallback((items: UploadItem[], select: boolean) => {
    if (!items.length) return;
    setUploads((prev) => {
      const existing = new Set(prev.map((item) => item.id));
      return [...items.filter((item) => !existing.has(item.id)), ...prev];
    });
    if (select) {
      setSelected((prev) => {
        const next = new Set(prev);
        items.forEach((item) => next.add(item.id));
        return next;
      });
    }
  }, []);

  const handleUpload = async (files: File[]) => {
    if (!files.length) return;
    setUploading(true);
    setImportNote(null);
    const archiveFiles = files.filter((file) => ARCHIVE_RE.test(file.name));
    const imageFiles = files.filter(
      (file) =>
        !ARCHIVE_RE.test(file.name) &&
        (file.type.startsWith("image/") || IMAGE_RE.test(file.name)),
    );
    const ignoredCount = files.length - archiveFiles.length - imageFiles.length;
    const added: UploadItem[] = [];
    const notes: string[] = [];
    let skipped = 0;
    let failed = 0;
    try {
      for (let i = 0; i < imageFiles.length; i += 8) {
        const chunk = imageFiles.slice(i, i + 8);
        try {
          const items = await uploadImages(chunk);
          added.push(...items);
        } catch (err) {
          failed += chunk.length;
          notes.push(err instanceof Error ? err.message : "Image upload failed.");
        }
      }
      for (const archive of archiveFiles) {
        try {
          const result = await importDatasetArchive(archive);
          added.push(...result.items);
          skipped += result.skipped_count;
          if (result.skipped_count || result.truncated) {
            notes.push(`${archive.name}: ${summarizeImport(result)}`);
          }
        } catch (err) {
          failed += 1;
          notes.push(
            `${archive.name}: ${err instanceof Error ? err.message : "Import failed."}`,
          );
        }
      }
      addItems(added, true);
      if (ignoredCount) notes.push(`${ignoredCount} non-image file(s) ignored.`);
      if (failed) notes.push(`${failed} file(s) failed.`);
      if (added.length) {
        const text = `${added.length} image(s) added${skipped ? `, ${skipped} skipped` : ""}${
          notes.length ? ` — ${notes[0]}` : ""
        }`;
        setImportNote({ tone: skipped || ignoredCount || failed ? "warn" : "ok", text });
        toast(`Added ${added.length} image(s).`, skipped || failed ? "info" : "success");
      } else {
        const text = notes.join(" · ") || "No images were added.";
        setImportNote({ tone: "danger", text });
        toast(text, "error");
      }
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await deleteUpload(id);
      setUploads((prev) => prev.filter((item) => item.id !== id));
      setSelected((prev) => {
        const next = new Set(prev);
        next.delete(id);
        return next;
      });
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not delete image.", "error");
    }
  };

  const updateReclassSettings = (patch: Partial<ReclassSettings>) => {
    setReclassSettings((prev) => ({ ...prev, ...patch }));
  };

  const handleDatasetImported = useCallback((dataset: YoloDataset) => {
    setYoloDatasets((prev) => [
      dataset,
      ...prev.filter((item) => item.id !== dataset.id),
    ]);
    setActiveDataset(dataset);
    setSelectedSplit("all");
  }, []);

  const handleDatasetValidated = useCallback((dataset: YoloDataset) => {
    setYoloDatasets((prev) =>
      prev.map((item) => (item.id === dataset.id ? dataset : item)),
    );
    setActiveDataset((prev) =>
      prev && prev.id === dataset.id ? dataset : prev,
    );
    setSelectedSplit((prev) => {
      if (prev === "all") return prev;
      return dataset.splits.some((split) => split.name === prev) ? prev : "all";
    });
  }, []);

  const handleSelectDataset = (id: string) => {
    const next = yoloDatasets.find((item) => item.id === id) ?? null;
    setActiveDataset(next);
    setSelectedSplit("all");
  };

  const startReclassRun = async () => {
    if (!meta || starting) return;
    if (!activeDataset) {
      toast("Import and validate a YOLO dataset first.", "error");
      return;
    }
    setStarting(true);
    try {
      const res = await startReclass({
        ...reclassSettings,
        dataset_id: activeDataset.id,
        split: selectedSplit,
        label: `Reclassification · ${activeDataset.name}`,
      });
      followLiveRef.current = true;
      setHistory((prev) => upsertRun(prev, res.run));
      setRun(res.run.status === "running" ? res.run : activeJob || res.run);
      void refreshRuns();
    } catch (err) {
      toast(
        err instanceof Error ? err.message : "Could not start reclassification.",
        "error",
      );
    } finally {
      setStarting(false);
    }
  };

  const enqueueBatch = async (imageIds: string[], label?: string): Promise<boolean> => {
    if (!category || !pipeline || !prep || !settings) return false;
    if (!imageIds.length) {
      toast("Select at least one image.", "error");
      return false;
    }
    setStarting(true);
    try {
      await updateSettings({
        categories: category,
        pipeline,
        preprocessing: prep,
      });
      const res = await startBatch({
        images: imageIds,
        label: label || "",
        categories: category.classes,
        category_definitions: category.definitions,
        category_strategy: category.strategy as CategoryStrategy,
        max_rounds: pipeline.max_rounds,
        score_threshold: pipeline.score_threshold,
        detector_temp: pipeline.detector_temp,
        judge_temp: pipeline.judge_temp,
        concurrency: pipeline.concurrency,
        customize_prompts: settings.prompts.customize,
        detector_template: settings.prompts.detector_template,
        judge_template: settings.prompts.judge_template,
        write_yolo_labels: pipeline.write_yolo_labels,
        preprocessing: { ...prep, enabled: prep.enabled },
      });
      followLiveRef.current = true;
      setHistory((prev) => upsertRun(prev, res.run));
      setRun(res.run.status === "running" ? res.run : activeJob || res.run);
      void refreshRuns();
      return true;
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not start batch.", "error");
      return false;
    } finally {
      setStarting(false);
    }
  };

  const start = async () => {
    if (task === "reclassification") {
      await startReclassRun();
      return;
    }
    if (!selected.size) {
      toast("Select at least one image.", "error");
      return;
    }
    await enqueueBatch(Array.from(selected), "Manual batch");
  };

  const handleImportSource = async (
    input: DatasetImportInput,
    options: { queue: boolean },
  ): Promise<boolean> => {
    setImporting(true);
    setImportNote(null);
    try {
      const result = await importDataset({
        source: input.source,
        source_type: "auto",
        provider: input.provider,
        recursive: input.recursive ?? true,
        max_items: input.maxItems,
        version: input.version || undefined,
        format: input.format || undefined,
        revision: input.revision || undefined,
        subpath: input.subpath || undefined,
        token: input.token || undefined,
        username: input.username || undefined,
        save_credentials: input.saveCredentials,
      });
      addItems(result.items, true);
      const warn = result.skipped_count > 0 || result.truncated;
      setImportNote({
        tone: warn ? "warn" : "ok",
        text: summarizeImport(result),
        result,
      });
      if (input.saveCredentials && input.token.trim()) {
        void reloadSettings();
      }
      if (result.items.length) {
        toast(`Imported ${result.imported} image(s).`, warn ? "info" : "success");
        if (options.queue) {
          const batchLimit = Math.max(1, meta?.limits.max_batch_images ?? 200);
          const ids = result.items.map((item) => item.id);
          const chunks = Math.ceil(ids.length / batchLimit);
          for (let i = 0; i < ids.length; i += batchLimit) {
            await enqueueBatch(
              ids.slice(i, i + batchLimit),
              `Imported: ${shortSource(input.source)}${chunks > 1 ? ` (${i / batchLimit + 1}/${chunks})` : ""}`,
            );
          }
        }
      } else {
        toast("No new images were imported.", "info");
      }
      return true;
    } catch (err) {
      const message = err instanceof Error ? err.message : "Import failed.";
      setImportNote({ tone: "danger", text: message });
      toast(message, "error");
      return false;
    } finally {
      setImporting(false);
    }
  };

  const cancelQueued = async (id: string) => {
    try {
      const res = await cancelBatch(id);
      toast(res.message, res.ok ? "info" : "error");
      await refreshRuns();
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not cancel queued batch.", "error");
    }
  };

  const cancel = async () => {
    const target = activeJob || (run && andActive(run) ? run : null);
    if (!target) return;
    try {
      const res = await cancelBatch(target.id);
      toast(res.message, res.ok ? "info" : "error");
      void refreshRuns();
    } catch (err) {
      toast(err instanceof Error ? err.message : "Cancel failed.", "error");
    }
  };

  const selectHistoryRun = (id: string) => {
    if (!id || id === run?.id) return;
    followLiveRef.current = false;
    setDetail(null);
    setDetailOpen(false);
    setActiveStem(null);
    void getRun(id)
      .then((full) => setRun(full))
      .catch((err) => toast(err instanceof Error ? err.message : "Could not load run.", "error"));
  };

  const activeBatch = activeJob || (run && run.status === "running" ? run : null);
  const progressJob =
    activeJob ||
    (run && (run.status === "queued" || run.status === "running") ? run : null) ||
    queuedJobs[0] ||
    null;
  const progressPct =
    progressJob && progressJob.total
      ? Math.round((progressJob.done / progressJob.total) * 100)
      : 0;
  const stems = run?.stems || [];
  const isReclassRun = run?.task === "reclassification";
  const registry = useMemo(() => {
    const map = new Map<string, { state: string; rounds_done: number; score: number | null }>();
    (run?.images || []).forEach((img) => map.set(img.stem, img));
    return map;
  }, [run]);
  const runOptions = useMemo(() => {
    const map = new Map<string, BatchRun>();
    history.forEach((item) => map.set(item.id, item));
    if (run) map.set(run.id, run);
    return Array.from(map.values())
      .filter((item) => item.status !== "queued" || item.id === run?.id)
      .sort(
        (a, b) =>
          (b.finished_at || b.started_at || 0) - (a.finished_at || a.started_at || 0),
      );
  }, [history, run]);

  if (!settings || !meta || !category || !pipeline || !prep) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading batch workspace…" />
      </div>
    );
  }

  const maxImages = meta.limits.max_batch_images;

  const downloadZip = () => {
    if (!run) return;
    const url = withToken(`/api/batch/runs/${run.id}/download`);
    const a = document.createElement("a");
    a.href = url;
    a.download =
      run.zip_filename ||
      (run.task === "reclassification"
        ? `labels_${run.id}.zip`
        : `batch_${run.id}.zip`);
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  return (
    <div className="flex flex-col gap-5">
      <PageHeader
        icon={<Layers size={19} />}
        title="Batch Processing"
        subtitle={
          <span className="flex flex-wrap items-center gap-2">
            <span>
              {activeBatch
                ? `${activeBatch.message} · ${activeBatch.done}/${
                    activeBatch.total || activeBatch.planned || 0
                  } done${activeBatch.failed ? ` · ${activeBatch.failed} failed` : ""}${
                    activeBatch.running ? ` · ${activeBatch.running} running` : ""
                  }`
                : run
                  ? `${run.message} · ${run.done}/${run.total || run.planned || 0} done${
                      run.failed ? ` · ${run.failed} failed` : ""
                    }${run.running ? ` · ${run.running} running` : ""}`
                  : task === "reclassification"
                    ? activeDataset
                      ? `${activeDataset.name} · ${
                          selectedSplit === "all"
                            ? activeDataset.eligible_images
                            : (activeDataset.splits.find(
                                (item) => item.name === selectedSplit,
                              )?.eligible_images ?? 0)
                        } image(s) · ${
                          selectedSplit === "all"
                            ? activeDataset.total_boxes
                            : (activeDataset.splits.find(
                                (item) => item.name === selectedSplit,
                              )?.total_boxes ?? 0)
                        } box(es) · ${activeDataset.classes.length} dataset class(es)`
                      : "Import and validate a YOLO dataset to reclassify"
                    : `${selected.size} image(s) selected · ${category.strategy} mode · ${uploads.length} in library`}
            </span>
            {queuedJobs.length ? (
              <Badge tone="warn">{queuedJobs.length} queued</Badge>
            ) : null}
            {activeBatch || run ? (
              <Badge
                tone={
                  (activeBatch || run)?.status === "done"
                    ? "ok"
                    : (activeBatch || run)?.status === "error" ||
                        (activeBatch || run)?.status === "cancelled"
                      ? "danger"
                      : (activeBatch || run)?.status === "running"
                        ? "warn"
                        : "neutral"
                }
              >
                {(activeBatch || run)?.status}
              </Badge>
            ) : null}
          </span>
        }
        actions={
          activeBatch ? (
            <Button variant="danger" onClick={cancel}>
              <Square size={14} /> Stop
            </Button>
          ) : (
            <Button
              onClick={() => void start()}
              loading={starting}
              disabled={
                task === "reclassification"
                  ? !activeDataset
                  : !selected.size
              }
            >
              <Play size={15} />{" "}
              {task === "reclassification"
                ? "Start reclassification"
                : "Start free annotation"}
            </Button>
          )
        }
      />

      {progressJob ? (
        <Card className="p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold" style={{ color: "var(--muted)" }}>
              {progressJob.status === "queued"
                ? progressJob.message || "Waiting in queue…"
                : `${progressJob.done} / ${progressJob.total || progressJob.planned || 0} images`}
            </div>
            <span className="text-xs font-bold tabular-nums" style={{ color: "var(--text)" }}>
              {progressJob.status === "queued" ? "Waiting" : `${progressPct}%`}
            </span>
          </div>
          {progressJob.status !== "queued" ? (
            <div className="mt-2">
              <ProgressBar percent={progressPct} />
            </div>
          ) : null}
          {queuedJobs.length ? (
            <div
              className="mt-3 flex flex-col gap-1.5 border-t pt-3"
              style={{ borderColor: "var(--border)" }}
            >
              <div className="label mb-0">Queue · {queuedJobs.length} waiting</div>
              {queuedJobs.map((job, idx) => (
                <div
                  key={job.id}
                  className="flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5"
                  style={{ background: "var(--surface-2)" }}
                >
                  <div className="min-w-0">
                    <div
                      className="truncate text-xs font-semibold"
                      style={{ color: "var(--text)" }}
                    >
                      #{idx + 1} · {job.label || `run_${job.id}`}
                    </div>
                    <div className="flex items-center gap-1.5 text-[10px]" style={{ color: "var(--muted)" }}>
                      <Badge tone={job.task === "reclassification" ? "info" : "neutral"}>
                        {shortTaskLabel(job.task)}
                      </Badge>
                      <span>{job.planned || job.total || 0} image(s) · waiting</span>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void cancelQueued(job.id)}
                    className="inline-flex shrink-0 items-center gap-1 text-[11px] font-semibold hover:underline"
                    style={{ color: "var(--danger)" }}
                    title="Cancel queued batch"
                  >
                    <XCircle size={12} /> Cancel
                  </button>
                </div>
              ))}
            </div>
          ) : null}
          {progressJob.logs ? (
            <details className="mt-3">
              <summary
                className="cursor-pointer text-[11px] font-semibold"
                style={{ color: "var(--muted)" }}
              >
                Run logs
              </summary>
              <pre className="code-block scroll-thin mt-2 max-h-40 whitespace-pre-wrap">
                {progressJob.logs}
              </pre>
            </details>
          ) : null}
        </Card>
      ) : null}

      <div className="grid gap-5 xl:grid-cols-[minmax(360px,420px)_1fr]">
        {/* Left: inputs and settings */}
        <div className="flex flex-col gap-4">
          <Card className="p-4">
            <div className="label">Task</div>
            <Segmented
              value={task}
              options={[
                { value: "free_annotation", label: "Free annotation" },
                { value: "reclassification", label: "Reclassification" },
              ]}
              onChange={setTask}
            />
            <div className="hint mt-2">
              {task === "free_annotation"
                ? "Detect objects from scratch on library images with the detector/judge pipeline."
                : "Relabel boxes in a validated YOLO dataset imported from a server path, archive URL or archive upload — original files are never modified."}
            </div>
          </Card>

          {task === "free_annotation" ? (
            <>
              <DatasetCard
                subtitle="Free annotation image library — upload files, folders or archives, or import from Kaggle, Hugging Face, Roboflow, a URL or a server path."
                badges={
                  <>
                    <Badge tone="accent">Library</Badge>
                    <Badge tone="neutral">{uploads.length} image(s)</Badge>
                    <Badge tone={selected.size ? "ok" : "neutral"}>
                      {selected.size} selected
                    </Badge>
                  </>
                }
              >
                <ImageGallery
                  items={uploads}
                  selected={selected}
                  onToggle={(id) =>
                    setSelected((prev) => {
                      const next = new Set(prev);
                      if (next.has(id)) next.delete(id);
                      else next.add(id);
                      return next;
                    })
                  }
                  onSelectAll={() =>
                    setSelected(new Set(uploads.map((item) => item.id)))
                  }
                  onClearSelection={() => setSelected(new Set())}
                  onUpload={handleUpload}
                  onDelete={handleDelete}
                  uploading={uploading}
                  maxImages={maxImages}
                  onImport={handleImportSource}
                  importing={importing}
                  importNote={importNote}
                  maxImportMb={meta.limits.max_import_mb}
                  maxImportFiles={meta.limits.max_import_files}
                  allowLocalImport={meta.limits.allow_local_import}
                  providerMeta={meta.dataset_providers}
                />
              </DatasetCard>

              <Card className="p-4">
                <CardHeader
                  icon={<Settings2 size={17} />}
                  title="Free annotation settings"
                  subtitle="Dynamic sections with one-line summaries. Values are kept when you switch tasks."
                />
                <div className="mt-4 flex flex-col gap-2.5">
                  <Collapsible
                    title="Categories"
                    subtitle={categorySummary(category)}
                    defaultOpen
                    right={<Badge tone="accent">{category.strategy}</Badge>}
                  >
                    <CategoryPanel
                      value={category}
                      onChange={(patch) => setCategory({ ...category, ...patch })}
                      meta={meta}
                    />
                  </Collapsible>

                  <Collapsible
                    title="Detector / judge loop"
                    subtitle={pipelineSummary(pipeline)}
                    right={
                      <Badge tone={pipeline.max_rounds > 1 ? "info" : "neutral"}>
                        {pipeline.max_rounds > 1
                          ? `${pipeline.max_rounds} rounds`
                          : "1 round"}
                      </Badge>
                    }
                  >
                    <PipelinePanel
                      value={pipeline}
                      onChange={(patch) => setPipeline({ ...pipeline, ...patch })}
                    />
                    <div className="mt-3 text-[11px]" style={{ color: "var(--muted)" }}>
                      Prompt overrides come from the{" "}
                      <a href="/prompts" className="font-semibold underline" style={{ color: "var(--accent)" }}>
                        Prompt Templates
                      </a>{" "}
                      tab ({settings.prompts.customize ? "custom prompts enabled" : "built-in prompts"}).
                    </div>
                  </Collapsible>

                  <Collapsible
                    title="Preprocessing"
                    subtitle={prepSummary(prep)}
                    right={
                      <Badge tone={prep.enabled ? "ok" : "neutral"}>
                        {prep.enabled ? "On" : "Off"}
                      </Badge>
                    }
                  >
                    <PreprocessingPanel
                      value={prep}
                      onChange={(patch) => setPrep({ ...prep, ...patch })}
                    />
                  </Collapsible>
                </div>
              </Card>
            </>
          ) : (
            <>
              <YoloDatasetCard
                dataset={activeDataset}
                datasets={yoloDatasets}
                split={selectedSplit}
                onSplitChange={setSelectedSplit}
                onSelectDataset={handleSelectDataset}
                onDatasetImported={handleDatasetImported}
                onDatasetValidated={handleDatasetValidated}
                allowLocalImport={meta.limits.allow_local_import}
                disabled={starting}
              />
              <Card className="p-4">
                <CardHeader
                  icon={<Settings2 size={17} />}
                  title="Reclassification settings"
                  subtitle="Class mapping, relabel options and filters. Values are kept when you switch tasks."
                />
                <div className="mt-4">
                  <ReclassSettingsPanel
                    value={reclassSettings}
                    onChange={updateReclassSettings}
                  />
                </div>
              </Card>
            </>
          )}
        </div>

        {/* Right: results */}
        <div className="flex flex-col gap-4">
          <Card className="flex min-h-[320px] flex-col p-4">
            <CardHeader
              icon={<Layers size={17} />}
              title={isReclassRun ? "Reclassification results" : "Results"}
              subtitle={
                isReclassRun && run
                  ? run.status === "queued"
                    ? "Waiting in queue…"
                    : run.status === "running"
                      ? "Relabeling boxes live…"
                      : `${run.files_count ?? run.files?.length ?? 0} relabeled label file(s)`
                  : stems.length
                    ? `${stems.length} image(s) in this run`
                    : run
                      ? run.status === "queued"
                        ? "Waiting in queue…"
                        : run.status === "running"
                          ? "Processing images…"
                          : "No result images in this run."
                      : "Run a batch to populate results."
              }
              actions={
                <div className="flex flex-wrap items-center justify-end gap-2">
                  {runOptions.length ? (
                    <Select
                      aria-label="Run history"
                      value={run?.id || ""}
                      onChange={(e) => selectHistoryRun(e.target.value)}
                      className="!w-auto max-w-[250px] !py-1.5 !text-xs"
                    >
                      {!run ? <option value="">Run history</option> : null}
                      {runOptions.map((item) => (
                        <option key={item.id} value={item.id}>
                          run_{item.id} · {shortTaskLabel(item.task)} ·{" "}
                          {item.total || item.planned || 0} img · {item.status}
                        </option>
                      ))}
                    </Select>
                  ) : null}
                  <Badge
                    tone={
                      isReclassRun
                        ? (run?.files_count ?? run?.files?.length ?? 0)
                          ? "accent"
                          : "neutral"
                        : stems.length
                          ? "accent"
                          : "neutral"
                    }
                  >
                    {isReclassRun
                      ? `${run?.files_count ?? run?.files?.length ?? 0} labels`
                      : `${stems.length} results`}
                  </Badge>
                  {run?.zip_available ? (
                    <Button variant="ghost" className="!px-2.5 !py-1.5 text-xs" onClick={downloadZip}>
                      <FileDown size={14} />{" "}
                      {isReclassRun ? "Download labels ZIP" : "Download ZIP"}
                    </Button>
                  ) : null}
                </div>
              }
            />
            <div className="mt-3">
              {isReclassRun && run ? (
                <ReclassResults run={run} />
              ) : stems.length ? (
                <div className="scroll-thin grid max-h-[560px] grid-cols-2 gap-3 overflow-auto pr-1 sm:grid-cols-3">
                  {stems.map((stem) => {
                    const info = registry.get(stem);
                    const m = stateMeta(info?.state);
                    const src = run
                      ? withToken(`/api/batch/runs/${run.id}/images/${encodeURIComponent(stem)}/source`)
                      : "";
                    return (
                      <button
                        key={stem}
                        type="button"
                        onClick={() => openStem(stem)}
                        className={cx(
                          "group overflow-hidden rounded-xl border text-left transition-shadow hover:shadow-md",
                          activeStem === stem && "ring-2",
                        )}
                        style={{
                          borderColor: "var(--border)",
                          boxShadow:
                            activeStem === stem
                              ? "0 0 0 2px color-mix(in srgb, var(--accent) 40%, transparent)"
                              : undefined,
                        }}
                      >
                        <div className="relative">
                          <img src={src} alt={stem} className="h-32 w-full object-cover" loading="lazy" />
                          <div className="absolute left-1.5 top-1.5">
                            <Badge tone={m.tone as "ok" | "warn" | "danger" | "neutral"}>
                              {m.icon}
                              {m.label}
                            </Badge>
                          </div>
                        </div>
                        <div className="px-2 py-1.5">
                          <div className="truncate text-xs font-semibold" style={{ color: "var(--text)" }}>
                            {stem}
                          </div>
                          <div className="flex items-center justify-between text-[10px]" style={{ color: "var(--muted)" }}>
                            <span>{info?.rounds_done ? `round ${info.rounds_done}` : "—"}</span>
                            <span>{info?.score !== null && info?.score !== undefined ? `score ${info.score}/10` : ""}</span>
                          </div>
                        </div>
                      </button>
                    );
                  })}
                </div>
              ) : run ? (
                <div className="flex flex-col items-center gap-2 py-10">
                  <Spinner label="Waiting for the first results…" />
                </div>
              ) : (
                <EmptyState
                  icon={<Layers size={24} />}
                  title="No results yet"
                  description={
                    task === "reclassification"
                      ? "Import and validate a YOLO dataset, pick the splits to process, then start reclassification. Relabeled files and stats appear here live."
                      : "Select images, tune the categories, then start a batch. Results appear here live over a streaming connection."
                  }
                />
              )}
            </div>
          </Card>
        </div>
      </div>

      <Drawer
        open={detailOpen && !!detail}
        onClose={() => setDetailOpen(false)}
        title={
          <span className="flex items-center gap-2">
            <ScanEye size={16} style={{ color: "var(--accent)" }} />
            <span className="truncate">{detail?.stem}</span>
          </span>
        }
        actions={
          detail ? (
            <OverflowMenu
              items={[
                {
                  label: "Copy detections JSON",
                  icon: <Copy size={13} />,
                  onClick: copyDetectionsJson,
                  disabled: !selectedRoundInfo,
                },
                {
                  label: "Copy raw output",
                  icon: <Copy size={13} />,
                  onClick: copyRawOutput,
                  disabled: !selectedRoundInfo?.raw_text,
                },
              ]}
            />
          ) : null
        }
        wide
      >
        {detailLoading || !detail ? (
          <div className="flex min-h-[240px] items-center justify-center">
            <Spinner label="Loading detection detail…" />
          </div>
        ) : (
          <div className="flex flex-col gap-4 lg:flex-row">
            <div className="min-w-0 flex-1">
              <DetectionViewer
                imageUrl={withToken(
                  `/api/batch/runs/${run?.id}/images/${encodeURIComponent(detail.stem)}/source?round=${roundSel}&grid=${showGrid ? "true" : "false"}`,
                )}
                annotations={detail.annotations}
                width={detail.width}
                height={detail.height}
                title="Annotated result"
              />
            </div>
            <div className="flex w-full flex-col gap-3 lg:w-[320px]">
              <div className="grid grid-cols-2 gap-2">
                <div className="panel-flat px-3 py-2">
                  <div className="label mb-0">Detections</div>
                  <div className="text-lg font-extrabold" style={{ color: "var(--text)" }}>
                    {detail.detections_count}
                  </div>
                </div>
                <div className="panel-flat px-3 py-2">
                  <div className="label mb-0">Size</div>
                  <div className="text-sm font-extrabold" style={{ color: "var(--text)" }}>
                    {detail.width}×{detail.height}
                  </div>
                </div>
              </div>

              <div>
                <div className="label">Round</div>
                <Segmented
                  value={roundSel}
                  onChange={changeRound}
                  options={[
                    { value: "best", label: "Best" },
                    ...detail.rounds.map((r) => ({
                      value: String(r.round),
                      label: `R${r.round} · ${r.score}`,
                    })),
                  ]}
                />
              </div>

              <div
                className="rounded-lg border px-3 py-2"
                style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
              >
                <Toggle
                  checked={showGrid}
                  onChange={setShowGrid}
                  label="Show coordinate grid"
                  hint="Overlay the preprocessing grid on the source image."
                />
              </div>

              <div className="scroll-thin flex max-h-[280px] flex-col gap-2 overflow-auto">
                {detail.rounds.map((r) => (
                  <div
                    key={r.round}
                    className="rounded-lg border px-3 py-2"
                    style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-bold" style={{ color: "var(--text)" }}>
                        Round {r.round}
                      </span>
                      <Badge tone={r.score >= 8 ? "ok" : r.score >= 5 ? "warn" : "danger"}>
                        {r.score}/10
                      </Badge>
                    </div>
                    <div className="mt-1 text-[11px]" style={{ color: "var(--muted)" }}>
                      {r.detections_count ?? 0} detection(s)
                    </div>
                    {r.feedback ? (
                      <div className="mt-1 line-clamp-4 text-[11px]" style={{ color: "var(--text-soft)" }}>
                        {r.feedback}
                      </div>
                    ) : null}
                  </div>
                ))}
                {detail.rounds.length === 0 ? (
                  <div className="text-xs" style={{ color: "var(--muted)" }}>
                    No round history recorded.
                  </div>
                ) : null}
              </div>

              {selectedRoundInfo ? (
                <details
                  className="rounded-lg border px-3 py-2"
                  style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
                >
                  <summary className="cursor-pointer text-xs font-bold" style={{ color: "var(--text)" }}>
                    Raw diagnostics · round {selectedRoundInfo.round}
                  </summary>
                  {selectedRoundInfo.parse_error ? (
                    <div
                      className="mt-2 rounded-md px-2 py-1.5 text-[11px]"
                      style={{ background: "color-mix(in srgb, var(--danger) 14%, transparent)", color: "var(--text)" }}
                    >
                      <div className="font-bold">Parse error</div>
                      <div className="break-words">{selectedRoundInfo.parse_error}</div>
                    </div>
                  ) : null}
                  <div className="label mt-2">Detector raw output</div>
                  <pre className="code-block scroll-thin mt-1 max-h-32 overflow-auto whitespace-pre-wrap text-[11px]">
                    {selectedRoundInfo.raw_text || "(no raw response recorded)"}
                  </pre>
                </details>
              ) : null}

              {selectedRoundInfo ? (
                <details
                  className="rounded-lg border px-3 py-2"
                  style={{ borderColor: "var(--border)", background: "var(--surface-2)" }}
                >
                  <summary className="cursor-pointer text-xs font-bold" style={{ color: "var(--text)" }}>
                    Detections JSON · round {selectedRoundInfo.round}
                  </summary>
                  <pre className="code-block scroll-thin mt-1 max-h-44 overflow-auto whitespace-pre-wrap text-[11px]">
                    {JSON.stringify(selectedRoundInfo.detections || [], null, 2)}
                  </pre>
                </details>
              ) : null}
            </div>
          </div>
        )}
      </Drawer>
    </div>
  );
}
