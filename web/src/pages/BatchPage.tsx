import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertCircle,
  CheckCircle2,
  CircleDashed,
  FileDown,
  Layers,
  Play,
  Radio,
  RefreshCw,
  Settings2,
  Square,
  XCircle,
} from "lucide-react";
import { useApp } from "../state/AppContext";
import {
  cancelBatch,
  getImageDetail,
  getRun,
  getRunBoxes,
  listImageDatasets,
  listRuns,
  listYoloDatasets,
  startBatch,
  startReclass,
  subscribeSse,
  validateFolderSource,
  withToken,
  type BatchBoxOverlay,
} from "../lib/api";
import type {
  BatchRun,
  BatchTask,
  CategoryStrategy,
  DecisionsSettings,
  ImageDetail,
  ManagedDataset,
  PipelineSettings,
  Preprocessing,
  ReclassSettings,
} from "../lib/types";
import {
  CategoryPanel,
  parseClasses,
  type CategoryValue,
} from "../components/CategoryPanel";
import { PipelinePanel } from "../components/PipelinePanel";
import { PreprocessingPanel } from "../components/PreprocessingPanel";
import { BatchResultsGrid } from "../components/BatchResultsGrid";
import { BatchDetailDrawer } from "../components/BatchDetailDrawer";
import {
  DEFAULT_RECLASS_SETTINGS,
  ReclassSettingsPanel,
} from "../components/ReclassSettingsPanel";
import { ReclassResults } from "../components/ReclassResults";
import {
  DataSourceCard,
  type DataSourceMode,
  type FolderSourceState,
} from "../components/DataSourceCard";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Collapsible,
  EmptyState,
  PageHeader,
  ProgressBar,
  Segmented,
  Select,
  Spinner,
} from "../components/ui";
import { copyText, cx } from "../lib/format";
import { formatRunOptionLabel } from "../lib/viewer";

const BATCH_STATE_KEY = "llmog.batch.state";

interface PersistedBatchState {
  task?: BatchTask;
  sourceModes?: Partial<Record<BatchTask, DataSourceMode>>;
  folderPaths?: Partial<Record<BatchTask, string>>;
  selectedSplit?: string;
  imageDatasetId?: string | null;
  yoloDatasetId?: string | null;
}

function readPersistedBatchState(): PersistedBatchState {
  try {
    const raw = sessionStorage.getItem(BATCH_STATE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as PersistedBatchState;
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

function upsertRun(list: BatchRun[], run: BatchRun): BatchRun[] {
  const index = list.findIndex((item) => item.id === run.id);
  if (index === -1) return [{ ...run, source: run.source || "live" }, ...list];
  const next = list.slice();
  next[index] = { ...list[index], ...run };
  return next;
}

function isLiveRun(run: BatchRun): boolean {
  return run.status === "queued" || run.status === "running";
}

function shortTaskLabel(task?: string): string {
  return task === "reclassification" ? "Reclass" : "Annotate";
}

function categorySummary(category: CategoryValue): string {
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

function pipelineSummary(pipeline: PipelineSettings): string {
  const parts = [`${pipeline.max_rounds} round${pipeline.max_rounds === 1 ? "" : "s"}`];
  if (pipeline.max_rounds > 1) parts.push(`score ≥ ${pipeline.score_threshold}`);
  parts.push(`${pipeline.concurrency} worker${pipeline.concurrency === 1 ? "" : "s"}`);
  if (pipeline.write_yolo_labels) parts.push("YOLO labels");
  return parts.join(" · ");
}

function prepSummary(prep: Preprocessing): string {
  if (!prep.enabled) return "Off · model receives original image";
  const parts = [`${prep.short_edge}px edge`];
  if (prep.contrast_method && prep.contrast_method !== "none") parts.push(prep.contrast_method);
  if (prep.som_enabled) parts.push("SoM");
  if (prep.tiling_enabled) parts.push("tiled");
  if (prep.pad_square) parts.push("square");
  if (prep.crop_verify_enabled) parts.push("crop verify");
  return parts.join(" · ");
}

export function BatchPage() {
  const {
    settings,
    meta,
    updateSettings,
    toast,
    refreshRuns: refreshGlobalRuns,
  } = useApp();
  const [searchParams, setSearchParams] = useSearchParams();
  const [persisted] = useState(readPersistedBatchState);

  const patchSearchParams = useCallback(
    (updates: Record<string, string | null>) => {
      setSearchParams(
        (prev) => {
          const next = new URLSearchParams(prev);
          Object.entries(updates).forEach(([key, value]) => {
            if (value === null) next.delete(key);
            else next.set(key, value);
          });
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const initialTask: BatchTask = (() => {
    const fromUrl = searchParams.get("task");
    if (fromUrl === "reclassification" || fromUrl === "free_annotation") return fromUrl;
    if (persisted.task === "reclassification" || persisted.task === "free_annotation") {
      return persisted.task;
    }
    return "free_annotation";
  })();

  const [task, setTask] = useState<BatchTask>(initialTask);
  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [pipeline, setPipeline] = useState<PipelineSettings | null>(null);
  const [prep, setPrep] = useState<Preprocessing | null>(null);
  const [decisions, setDecisions] = useState<DecisionsSettings | null>(null);

  const [reclassSettings, setReclassSettings] = useState<ReclassSettings>({
    ...DEFAULT_RECLASS_SETTINGS,
  });
  const [imageDatasets, setImageDatasets] = useState<ManagedDataset[]>([]);
  const [activeImageDataset, setActiveImageDataset] = useState<ManagedDataset | null>(null);
  const [yoloDatasets, setYoloDatasets] = useState<ManagedDataset[]>([]);
  const [activeDataset, setActiveDataset] = useState<ManagedDataset | null>(null);
  const [sourceModes, setSourceModes] = useState<Record<BatchTask, DataSourceMode>>({
    free_annotation: persisted.sourceModes?.free_annotation || "folder",
    reclassification: persisted.sourceModes?.reclassification || "folder",
  });
  const [folderStates, setFolderStates] = useState<Record<BatchTask, FolderSourceState>>({
    free_annotation: {
      path: persisted.folderPaths?.free_annotation || "",
      summary: null,
      error: null,
      validating: false,
    },
    reclassification: {
      path: persisted.folderPaths?.reclassification || "",
      summary: null,
      error: null,
      validating: false,
    },
  });
  const [selectedSplit, setSelectedSplit] = useState<string>(
    persisted.selectedSplit || "all",
  );

  const [run, setRun] = useState<BatchRun | null>(null);
  const [history, setHistory] = useState<BatchRun[]>([]);
  const [starting, setStarting] = useState(false);

  const [activeStem, setActiveStem] = useState<string | null>(null);
  const [detail, setDetail] = useState<ImageDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [roundSel, setRoundSel] = useState<string>("best");
  const [detailOpen, setDetailOpen] = useState(false);
  const [showGrid, setShowGrid] = useState(true);
  const [boxes, setBoxes] = useState<Record<string, BatchBoxOverlay[]>>({});
  const [followingLive, setFollowingLive] = useState<boolean>(
    !searchParams.get("run"),
  );

  const initialRunIdRef = useRef<string | null>(searchParams.get("run"));
  const detailCacheRef = useRef<Map<string, ImageDetail>>(new Map());
  const detailSeqRef = useRef(0);
  const followLiveRef = useRef(!searchParams.get("run"));

  const setFollowLive = useCallback((value: boolean) => {
    followLiveRef.current = value;
    setFollowingLive(value);
  }, []);

  // keep URL in sync with the task tab
  useEffect(() => {
    patchSearchParams({ task });
  }, [task, patchSearchParams]);

  // persist source configuration for the browser session
  useEffect(() => {
    try {
      const state: PersistedBatchState = {
        task,
        sourceModes,
        folderPaths: {
          free_annotation: folderStates.free_annotation.path,
          reclassification: folderStates.reclassification.path,
        },
        selectedSplit,
        imageDatasetId: activeImageDataset?.id ?? null,
        yoloDatasetId: activeDataset?.id ?? null,
      };
      sessionStorage.setItem(BATCH_STATE_KEY, JSON.stringify(state));
    } catch {
      /* ignore storage failures */
    }
  }, [task, sourceModes, folderStates, selectedSplit, activeImageDataset?.id, activeDataset?.id]);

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
        if (initialRunIdRef.current) return prev;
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
    setDecisions((prev) => prev || { ...settings.decisions });
  }, [settings]);

  useEffect(() => {
    void listImageDatasets()
      .then((res) => {
        setImageDatasets(res.datasets);
        setActiveImageDataset((prev) => {
          if (prev) return res.datasets.find((item) => item.id === prev.id) ?? prev;
          const saved = persisted.imageDatasetId;
          if (saved) {
            const match = res.datasets.find((item) => item.id === saved);
            if (match) return match;
          }
          return res.datasets[0] ?? null;
        });
      })
      .catch(() => undefined);
    void listYoloDatasets()
      .then((res) => {
        setYoloDatasets(res.datasets);
        setActiveDataset((prev) => {
          if (prev) return res.datasets.find((item) => item.id === prev.id) ?? prev;
          const saved = persisted.yoloDatasetId;
          if (saved) {
            const match = res.datasets.find((item) => item.id === saved);
            if (match) return match;
          }
          return res.datasets[0] ?? null;
        });
      })
      .catch(() => undefined);
    void refreshRuns();
  }, [refreshRuns, persisted.imageDatasetId, persisted.yoloDatasetId]);

  // Load a run referenced by the URL once on mount.
  useEffect(() => {
    const id = initialRunIdRef.current;
    if (!id) return;
    void getRun(id)
      .then((full) => {
        initialRunIdRef.current = null;
        setRun(full);
      })
      .catch((err) => {
        initialRunIdRef.current = null;
        setFollowLive(true);
        patchSearchParams({ run: null });
        toast(err instanceof Error ? err.message : "Could not load run.", "error");
        void refreshRuns();
      });
  }, [patchSearchParams, refreshRuns, setFollowLive, toast]);

  // Reflect the visible run in the URL.
  useEffect(() => {
    if (run?.id && searchParams.get("run") !== run.id) {
      patchSearchParams({ run: run.id });
    }
  }, [run?.id, searchParams, patchSearchParams]);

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
    (run && isLiveRun(run) ? run.id : null);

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
            void refreshGlobalRuns();
          }, 200);
        }
      },
      () => undefined,
    );
    return () => stop?.();
  }, [watchId, refreshRuns, refreshGlobalRuns, toast]);

  const loadDetail = useCallback(
    async (id: string, stem: string, round: string, showDrawer: boolean, force = false) => {
      const key = `${id}:${stem}:${round}`;
      if (force) detailCacheRef.current.delete(key);
      const cached = force ? undefined : detailCacheRef.current.get(key);
      if (cached) {
        detailSeqRef.current += 1;
        setDetail(cached);
        setDetailLoading(false);
        if (showDrawer) setDetailOpen(true);
        return;
      }
      const seq = ++detailSeqRef.current;
      setDetailLoading(true);
      if (showDrawer) setDetailOpen(true);
      try {
        const result = await getImageDetail(id, stem, round);
        if (detailCacheRef.current.size > 120) {
          const firstKey = detailCacheRef.current.keys().next().value;
          if (firstKey) detailCacheRef.current.delete(firstKey);
        }
        detailCacheRef.current.set(key, result);
        if (seq === detailSeqRef.current) {
          setDetail(result);
        }
      } catch (err) {
        if (seq === detailSeqRef.current) {
          toast(err instanceof Error ? err.message : "Could not load image detail.", "error");
        }
      } finally {
        if (seq === detailSeqRef.current) setDetailLoading(false);
      }
    },
    [toast],
  );

  // Refresh the open detail when its image finishes.
  useEffect(() => {
    if (!run || !activeStem || !detailOpen) return;
    const info = run.images?.find((img) => img.stem === activeStem);
    if (info?.state === "done") {
      void loadDetail(run.id, activeStem, roundSel, false, true);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run?.done, run?.status, run?.id]);

  // Reset the open image detail whenever the visible run changes.
  useEffect(() => {
    detailSeqRef.current += 1;
    setDetail(null);
    setDetailLoading(false);
    setDetailOpen(false);
    setActiveStem(null);
    setRoundSel("best");
  }, [run?.id]);

  // Fetch normalized boxes for annotated grid thumbnails.
  useEffect(() => {
    if (!run?.id || run.task === "reclassification") {
      setBoxes({});
      return;
    }
    let cancelled = false;
    const load = () => {
      void getRunBoxes(run.id)
        .then((res) => {
          if (!cancelled) setBoxes(res.boxes || {});
        })
        .catch(() => undefined);
    };
    load();
    if (isLiveRun(run)) {
      const timer = window.setInterval(load, 2500);
      return () => {
        cancelled = true;
        window.clearInterval(timer);
      };
    }
    return () => {
      cancelled = true;
    };
  }, [run?.id, run?.task, run?.done, run?.status]);

  const openStem = (stem: string) => {
    if (!run) return;
    if (stem !== activeStem) setDetail(null);
    setActiveStem(stem);
    setRoundSel("best");
    void loadDetail(run.id, stem, "best", true);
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

  const updateReclassSettings = (patch: Partial<ReclassSettings>) => {
    setReclassSettings((prev) => ({ ...prev, ...patch }));
  };

  const handleModeChange = (mode: DataSourceMode) => {
    setSourceModes((prev) => ({ ...prev, [task]: mode }));
    if (task === "reclassification") setSelectedSplit("all");
  };

  const handleFolderPathChange = (path: string) => {
    setFolderStates((prev) => ({
      ...prev,
      [task]: { ...prev[task], path, summary: null, error: null },
    }));
    if (task === "reclassification") setSelectedSplit("all");
  };

  const validateCurrentFolder = async () => {
    const targetTask = task;
    const path = folderStates[targetTask].path.trim();
    if (!path) {
      toast("Enter a server folder path first.", "error");
      return;
    }
    setFolderStates((prev) => ({
      ...prev,
      [targetTask]: { ...prev[targetTask], validating: true, error: null },
    }));
    try {
      const res = await validateFolderSource({
        task: targetTask,
        path,
        image_extensions: ".jpg,.jpeg,.png",
      });
      setFolderStates((prev) => ({
        ...prev,
        [targetTask]: {
          ...prev[targetTask],
          summary: res.source,
          error: null,
          validating: false,
        },
      }));
      if (targetTask === "reclassification") setSelectedSplit("all");
      toast(
        targetTask === "reclassification"
          ? `Folder validated · ${res.source.eligible_images} image(s) · ${res.source.total_boxes} box(es).`
          : `Folder validated · ${res.source.eligible_images} image(s).`,
        "success",
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not validate folder.";
      setFolderStates((prev) => ({
        ...prev,
        [targetTask]: {
          ...prev[targetTask],
          summary: null,
          error: message,
          validating: false,
        },
      }));
      toast(message, "error");
    }
  };

  const handleDatasetImported = useCallback((dataset: ManagedDataset) => {
    if (dataset.kind === "yolo") {
      setYoloDatasets((prev) => [dataset, ...prev.filter((item) => item.id !== dataset.id)]);
      setActiveDataset(dataset);
    } else {
      setImageDatasets((prev) => [dataset, ...prev.filter((item) => item.id !== dataset.id)]);
      setActiveImageDataset(dataset);
    }
    setSelectedSplit("all");
  }, []);

  const handleDatasetValidated = useCallback((dataset: ManagedDataset) => {
    if (dataset.kind === "yolo") {
      setYoloDatasets((prev) =>
        prev.map((item) => (item.id === dataset.id ? dataset : item)),
      );
      setActiveDataset((prev) => (prev && prev.id === dataset.id ? dataset : prev));
    } else {
      setImageDatasets((prev) =>
        prev.map((item) => (item.id === dataset.id ? dataset : item)),
      );
      setActiveImageDataset((prev) => (prev && prev.id === dataset.id ? dataset : prev));
    }
    setSelectedSplit((prev) => {
      if (prev === "all" || dataset.kind !== "yolo") return prev;
      return dataset.splits.some((split) => split.name === prev) ? prev : "all";
    });
  }, []);

  const handleSelectDataset = (id: string) => {
    if (task === "reclassification") {
      const next = yoloDatasets.find((item) => item.id === id) ?? null;
      setActiveDataset(next);
      setSelectedSplit("all");
    } else {
      const next = imageDatasets.find((item) => item.id === id) ?? null;
      setActiveImageDataset(next);
    }
  };

  const currentFolder = folderStates[task];
  const currentSourceMode = sourceModes[task];
  const currentDataset = task === "reclassification" ? activeDataset : activeImageDataset;
  const currentDatasets = task === "reclassification" ? yoloDatasets : imageDatasets;
  const currentSourceSummary =
    currentSourceMode === "folder" ? currentFolder.summary : currentDataset;
  const selectedSplitStat =
    currentSourceSummary && task === "reclassification" && selectedSplit !== "all"
      ? currentSourceSummary.splits.find((item) => item.name === selectedSplit) ?? null
      : null;
  const selectedSourceImages = selectedSplitStat
    ? selectedSplitStat.eligible_images
    : currentSourceSummary?.eligible_images ?? 0;
  const selectedSourceBoxes = selectedSplitStat
    ? selectedSplitStat.total_boxes
    : currentSourceSummary?.total_boxes ?? 0;

  const preflight = useMemo<string | null>(() => {
    if (task === "reclassification") {
      const mode = sourceModes.reclassification;
      const folder = folderStates.reclassification;
      if (mode === "folder") {
        if (!folder.path.trim()) return "Enter a server YOLO folder path first.";
        if (folder.validating) return "Validating folder…";
        if (!folder.summary) return "Validate the folder to load its images and boxes.";
      } else if (!activeDataset) {
        return "Import and validate a YOLO dataset first.";
      }
      return null;
    }
    const mode = sourceModes.free_annotation;
    const folder = folderStates.free_annotation;
    if (mode === "folder") {
      if (!folder.path.trim()) return "Enter a server image folder path first.";
      if (folder.validating) return "Validating folder…";
      if (!folder.summary) return "Validate the folder to load its images.";
    } else if (!activeImageDataset) {
      return "Import and validate an image dataset first.";
    }
    if (settings?.endpoint_mode === "decisions") {
      if (!category || category.strategy === "free") {
        return "Decision models require Strict or Hybrid categories.";
      }
      if (!parseClasses(category.classes).length) {
        return "Decision models need at least one explicit category.";
      }
    }
    return null;
  }, [
    task,
    sourceModes,
    folderStates,
    activeDataset,
    activeImageDataset,
    settings?.endpoint_mode,
    category,
  ]);

  const startReclassRun = async () => {
    if (!meta || starting) return;
    const folder = folderStates.reclassification;
    const useFolder = sourceModes.reclassification === "folder";
    if (useFolder && !folder.summary) {
      toast("Validate a server YOLO folder first.", "error");
      return;
    }
    if (!useFolder && !activeDataset) {
      toast("Import and validate a YOLO dataset first.", "error");
      return;
    }
    setStarting(true);
    try {
      const source = useFolder
        ? { folder_path: folder.path.trim() }
        : { dataset_id: activeDataset?.id };
      const res = await startReclass({
        ...reclassSettings,
        ...source,
        split: selectedSplit,
        label: useFolder
          ? `Folder · ${folder.summary?.name || "YOLO folder"}`
          : `Dataset · ${activeDataset?.name || "YOLO dataset"}`,
      });
      setFollowLive(true);
      setHistory((prev) => upsertRun(prev, res.run));
      setRun(res.run.status === "running" ? res.run : activeJob || res.run);
      void refreshRuns();
      void refreshGlobalRuns();
    } catch (err) {
      toast(
        err instanceof Error ? err.message : "Could not start reclassification.",
        "error",
      );
    } finally {
      setStarting(false);
    }
  };

  const startFreeRun = async (
    source: { dataset_id?: string; folder_path?: string },
    label: string,
  ): Promise<boolean> => {
    if (!category || !pipeline || !prep || !settings) return false;
    setStarting(true);
    try {
      await updateSettings({
        categories: category,
        pipeline,
        preprocessing: prep,
        ...(settings.endpoint_mode === "decisions" && decisions ? { decisions } : {}),
      });
      const res = await startBatch({
        ...source,
        label,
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
      setFollowLive(true);
      setHistory((prev) => upsertRun(prev, res.run));
      setRun(res.run.status === "running" ? res.run : activeJob || res.run);
      void refreshRuns();
      void refreshGlobalRuns();
      return true;
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not start batch.", "error");
      return false;
    } finally {
      setStarting(false);
    }
  };

  const start = async () => {
    if (preflight) {
      toast(preflight, "error");
      return;
    }
    if (task === "reclassification") {
      await startReclassRun();
      return;
    }
    const useFolder = sourceModes.free_annotation === "folder";
    if (useFolder) {
      const folder = folderStates.free_annotation;
      if (!folder.summary) {
        toast("Validate a server image folder first.", "error");
        return;
      }
      await startFreeRun(
        { folder_path: folder.path.trim() },
        `Folder · ${folder.summary.name}`,
      );
      return;
    }
    if (!activeImageDataset) {
      toast("Import and validate an image dataset first.", "error");
      return;
    }
    await startFreeRun(
      { dataset_id: activeImageDataset.id },
      `Dataset · ${activeImageDataset.name}`,
    );
  };

  const cancelQueued = async (id: string) => {
    try {
      const res = await cancelBatch(id);
      toast(res.message, res.ok ? "info" : "error");
      await refreshRuns();
      void refreshGlobalRuns();
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not cancel queued batch.", "error");
    }
  };

  const cancel = async () => {
    const target = activeJob || (run && isLiveRun(run) ? run : null);
    if (!target) return;
    try {
      const res = await cancelBatch(target.id);
      toast(res.message, res.ok ? "info" : "error");
      void refreshRuns();
      void refreshGlobalRuns();
    } catch (err) {
      toast(err instanceof Error ? err.message : "Cancel failed.", "error");
    }
  };

  const selectHistoryRun = (id: string) => {
    if (!id || id === run?.id) return;
    setFollowLive(false);
    void getRun(id)
      .then((full) => setRun(full))
      .catch((err) => toast(err instanceof Error ? err.message : "Could not load run.", "error"));
  };

  const followLive = () => {
    setFollowLive(true);
    void refreshRuns();
  };

  const activeBatch = activeJob || (run && run.status === "running" ? run : null);
  const progressJob =
    activeJob ||
    (run && isLiveRun(run) ? run : null) ||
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

  const stemIndex = activeStem ? stems.indexOf(activeStem) : -1;
  const position =
    stemIndex >= 0 ? { index: stemIndex, total: stems.length } : null;

  if (!settings || !meta || !category || !pipeline || !prep) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading batch workspace…" />
      </div>
    );
  }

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

  const startLabel =
    task === "reclassification" ? "Start reclassification" : "Start free annotation";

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
                  : currentSourceSummary
                    ? `${currentSourceSummary.name} · ${selectedSourceImages} image(s)${
                        task === "reclassification"
                          ? ` · ${selectedSourceBoxes} box(es) · ${currentSourceSummary.classes.length} class(es)`
                          : ` · ${category.strategy} mode`
                      }`
                    : task === "reclassification"
                      ? "Validate a YOLO folder or choose a dataset to reclassify"
                      : "Validate an image folder or choose a dataset to annotate"}
            </span>
            {queuedJobs.length ? <Badge tone="warn">{queuedJobs.length} queued</Badge> : null}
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
      />

      {progressJob ? (
        <Card className="p-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-xs font-semibold" style={{ color: "var(--muted)" }}>
              <Badge tone={progressJob.task === "reclassification" ? "info" : "accent"}>
                {shortTaskLabel(progressJob.task)}
              </Badge>
              <span>
                {progressJob.label || progressJob.message || `run_${progressJob.id}`}
              </span>
              <span>
                ·{" "}
                {progressJob.status === "queued"
                  ? "Waiting in queue…"
                  : `${progressJob.done} / ${progressJob.total || progressJob.planned || 0} images`}
              </span>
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
              <summary className="cursor-pointer text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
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

          <DataSourceCard
            task={task}
            mode={sourceModes[task]}
            onModeChange={handleModeChange}
            maxImages={task === "reclassification" ? reclassSettings.num_samples : null}
            folder={currentFolder}
            onFolderPathChange={handleFolderPathChange}
            onValidateFolder={() => void validateCurrentFolder()}
            dataset={currentDataset}
            datasets={currentDatasets}
            split={selectedSplit}
            onSplitChange={setSelectedSplit}
            onSelectDataset={handleSelectDataset}
            onDatasetImported={handleDatasetImported}
            onDatasetValidated={handleDatasetValidated}
            allowLocalImport={meta.limits.allow_local_import}
            providerMeta={meta.dataset_providers}
            maxImportFiles={meta.limits.max_import_files}
            disabled={starting}
          />

          {task === "free_annotation" ? (
            <Card className="p-4">
              <CardHeader
                icon={<Settings2 size={17} />}
                title="Free annotation settings"
                subtitle="Sections keep their values when you switch tasks."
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
                      {pipeline.max_rounds > 1 ? `${pipeline.max_rounds} rounds` : "1 round"}
                    </Badge>
                  }
                >
                  <PipelinePanel
                    value={pipeline}
                    onChange={(patch) => setPipeline({ ...pipeline, ...patch })}
                  />
                  <div className="mt-3 text-[11px]" style={{ color: "var(--muted)" }}>
                    Prompt overrides come from the{" "}
                    <Link
                      to="/prompts"
                      className="font-semibold underline"
                      style={{ color: "var(--accent)" }}
                    >
                      Prompt Templates
                    </Link>{" "}
                    page ({settings.prompts.customize ? "custom prompts enabled" : "built-in prompts"}).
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
                    endpointMode={settings.endpoint_mode}
                    decisions={decisions ?? settings.decisions}
                    onDecisionsChange={(patch) =>
                      setDecisions((prev) => ({
                        ...(prev ?? settings.decisions),
                        ...patch,
                      }))
                    }
                  />
                </Collapsible>
              </div>
            </Card>
          ) : (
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
                  endpointMode={settings?.endpoint_mode}
                />
              </div>
            </Card>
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
                    ? `${stems.length} image(s)${run?.label ? ` · ${run.label}` : ""}`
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
                      className="!w-auto max-w-[280px] !py-1.5 !text-xs"
                    >
                      {!run ? <option value="">Run history</option> : null}
                      {runOptions.map((item) => (
                        <option key={item.id} value={item.id}>
                          {formatRunOptionLabel(item)} · {item.status}
                        </option>
                      ))}
                    </Select>
                  ) : null}
                  {!followingLive && hasLive ? (
                    <Button
                      variant="ghost"
                      className="!px-2.5 !py-1.5 text-xs"
                      onClick={followLive}
                      title="Follow the active run"
                    >
                      <Radio size={13} /> Follow live
                    </Button>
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
              ) : run && stems.length ? (
                <BatchResultsGrid
                  runId={run.id}
                  stems={stems}
                  registry={registry}
                  boxes={boxes}
                  activeStem={activeStem}
                  onOpen={openStem}
                />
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

      <BatchDetailDrawer
        open={detailOpen && !!detail}
        detail={detail}
        loading={detailLoading}
        runId={run?.id}
        roundSel={roundSel}
        onRoundChange={changeRound}
        showGrid={showGrid}
        onShowGridChange={setShowGrid}
        onClose={() => setDetailOpen(false)}
        onPrev={() => {
          if (stemIndex > 0) openStem(stems[stemIndex - 1]);
        }}
        onNext={() => {
          if (stemIndex >= 0 && stemIndex < stems.length - 1) openStem(stems[stemIndex + 1]);
        }}
        position={position}
        copyDetectionsJson={copyDetectionsJson}
        copyRawOutput={copyRawOutput}
      />

      {/* Sticky setup action bar */}
      <div
        className={cx(
          "sticky bottom-[68px] z-20 flex flex-wrap items-center justify-between gap-3 rounded-2xl border px-4 py-3 shadow-lg backdrop-blur-md lg:bottom-4",
        )}
        style={{
          borderColor: "var(--border)",
          background: "color-mix(in srgb, var(--surface) 92%, transparent)",
        }}
      >
        {activeBatch ? (
          <div className="flex min-w-0 items-center gap-2 text-xs" style={{ color: "var(--text-soft)" }}>
            <RefreshCw size={15} className="animate-spin" style={{ color: "var(--accent)" }} />
            <span className="truncate">
              {activeBatch.message} · {activeBatch.done}/{activeBatch.total || activeBatch.planned || 0} done
            </span>
          </div>
        ) : preflight ? (
          <div className="flex min-w-0 items-start gap-2 text-xs" style={{ color: "var(--warn-fg)" }}>
            <AlertCircle size={15} className="mt-0.5 shrink-0" />
            <span>{preflight}</span>
          </div>
        ) : (
          <div className="flex min-w-0 items-start gap-2 text-xs" style={{ color: "var(--text-soft)" }}>
            <CheckCircle2 size={15} className="mt-0.5 shrink-0" style={{ color: "var(--ok-fg)" }} />
            <span>
              Ready · {currentSourceSummary?.name || "source"} · {selectedSourceImages} image(s)
              {task === "reclassification" && selectedSourceBoxes
                ? ` · ${selectedSourceBoxes} box(es)`
                : ""}
            </span>
          </div>
        )}
        <div className="flex items-center gap-2">
          {activeBatch ? (
            <Button variant="danger" onClick={() => void cancel()}>
              <Square size={14} /> Stop
            </Button>
          ) : (
            <Button
              onClick={() => void start()}
              loading={starting}
              disabled={!!preflight}
              title={preflight || startLabel}
            >
              <Play size={15} /> {startLabel}
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
