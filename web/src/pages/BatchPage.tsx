import { useCallback, useEffect, useMemo, useRef, useState, type ReactElement } from "react";
import {
  CheckCircle2,
  CircleDashed,
  Copy,
  Download,
  FileDown,
  Image as ImageIcon,
  Layers,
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
  listRuns,
  listUploads,
  startBatch,
  subscribeSse,
  uploadImages,
  withToken,
} from "../lib/api";
import type {
  BatchRun,
  CategoryStrategy,
  ImageDetail,
  PipelineSettings,
  Preprocessing,
  UploadItem,
} from "../lib/types";
import { CategoryPanel, type CategoryValue } from "../components/CategoryPanel";
import { ImageGallery } from "../components/ImageGallery";
import { PipelinePanel } from "../components/PipelinePanel";
import { PreprocessingPanel } from "../components/PreprocessingPanel";
import { DetectionViewer } from "../components/DetectionViewer";
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  Modal,
  ProgressBar,
  Segmented,
  Spinner,
  Toggle,
} from "../components/ui";
import { copyText, cx, formatTime } from "../lib/format";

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

export function BatchPage() {
  const { settings, meta, updateSettings, toast } = useApp();

  const [uploads, setUploads] = useState<UploadItem[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [uploading, setUploading] = useState(false);

  const [category, setCategory] = useState<CategoryValue | null>(null);
  const [pipeline, setPipeline] = useState<PipelineSettings | null>(null);
  const [prep, setPrep] = useState<Preprocessing | null>(null);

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
    void listRuns()
      .then((res) => setHistory(res.runs))
      .catch(() => undefined);
  }, []);

  const runId = run?.id;
  const runStatus = run?.status;

  useEffect(() => {
    if (!runId) return;
    let stop: (() => void) | null = null;
    stop = subscribeSse<BatchRun>(
      `/api/batch/runs/${runId}/events`,
      (snap) => {
        setRun((prev) => (prev && prev.id === snap.id ? snap : prev ? prev : snap));
        if (snap.status === "done" || snap.status === "error" || snap.status === "cancelled") {
          stop?.();
        }
      },
      () => undefined,
    );
    return () => stop?.();
  }, [runId]);

  // Refresh the open detail when its image finishes.
  useEffect(() => {
    if (!run || !activeStem) return;
    const info = run.images?.find((img) => img.stem === activeStem);
    if (info?.state === "done") {
      void loadDetail(run.id, activeStem, roundSel, false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run?.done, run?.status]);

  useEffect(() => {
    if (runStatus === "done") {
      toast("Batch complete.", "success");
      void listRuns()
        .then((res) => setHistory(res.runs))
        .catch(() => undefined);
    } else if (runStatus === "error") {
      toast(run?.error || "Batch failed.", "error");
    } else if (runStatus === "cancelled") {
      toast("Batch cancelled.", "info");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runStatus]);

  const loadDetail = useCallback(
    async (id: string, stem: string, round: string, showModal: boolean) => {
      setDetailLoading(true);
      try {
        const result = await getImageDetail(id, stem, round);
        setDetail(result);
        if (showModal) setDetailOpen(true);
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

  const handleUpload = async (files: File[]) => {
    setUploading(true);
    try {
      const items = await uploadImages(files);
      setUploads((prev) => [...items, ...prev]);
      setSelected((prev) => {
        const next = new Set(prev);
        items.forEach((item) => next.add(item.id));
        return next;
      });
      toast(`Added ${items.length} image(s).`, "success");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Upload failed.", "error");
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

  const start = async () => {
    if (!category || !pipeline || !prep || !settings) return;
    if (!selected.size) {
      toast("Select at least one image.", "error");
      return;
    }
    setStarting(true);
    try {
      await updateSettings({
        categories: category,
        pipeline,
        preprocessing: prep,
      });
      const res = await startBatch({
        images: Array.from(selected),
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
      setRun(res.run);
      setDetail(null);
      setActiveStem(null);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Could not start batch.", "error");
    } finally {
      setStarting(false);
    }
  };

  const cancel = async () => {
    if (!run) return;
    try {
      const res = await cancelBatch(run.id);
      toast(res.message, res.ok ? "info" : "error");
    } catch (err) {
      toast(err instanceof Error ? err.message : "Cancel failed.", "error");
    }
  };

  const active = run && (run.status === "queued" || run.status === "running");
  const progressPct = run && run.total ? Math.round((run.done / run.total) * 100) : 0;
  const stems = run?.stems || [];
  const registry = useMemo(() => {
    const map = new Map<string, { state: string; rounds_done: number; score: number | null }>();
    (run?.images || []).forEach((img) => map.set(img.stem, img));
    return map;
  }, [run]);

  if (!settings || !meta || !category || !pipeline || !prep) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <Spinner label="Loading batch workspace…" />
      </div>
    );
  }

  const maxImages = meta.limits.max_batch_images;

  return (
    <div className="flex flex-col gap-5">
      {/* Run control bar */}
      <Card className="p-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div
              className="flex h-10 w-10 items-center justify-center rounded-xl"
              style={{ background: "color-mix(in srgb, var(--accent) 15%, transparent)" }}
            >
              <Layers size={19} style={{ color: "var(--accent)" }} />
            </div>
            <div>
              <div className="text-sm font-bold" style={{ color: "var(--text)" }}>
                {run ? run.message : "Ready to run a batch"}
              </div>
              <div className="text-xs" style={{ color: "var(--muted)" }}>
                {run
                  ? `${run.done}/${run.total} done${run.failed ? ` · ${run.failed} failed` : ""}${
                      run.running ? ` · ${run.running} running` : ""
                    }`
                  : `${selected.size} image(s) selected · ${category.strategy} mode`}
              </div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {run ? (
              <Badge
                tone={
                  run.status === "done"
                    ? "ok"
                    : run.status === "error" || run.status === "cancelled"
                      ? "danger"
                      : run.status === "running"
                        ? "warn"
                        : "neutral"
                }
              >
                {run.status}
              </Badge>
            ) : null}
            {run?.zip_available ? (
              <Button
                variant="ghost"
                onClick={() => {
                  const url = withToken(`/api/batch/runs/${run.id}/download`);
                  const a = document.createElement("a");
                  a.href = url;
                  a.download = `batch_${run.id}.zip`;
                  document.body.appendChild(a);
                  a.click();
                  a.remove();
                }}
              >
                <FileDown size={15} /> Download ZIP
              </Button>
            ) : null}
            {active ? (
              <Button variant="danger" onClick={cancel}>
                <Square size={14} /> Stop
              </Button>
            ) : (
              <Button onClick={start} loading={starting} disabled={!selected.size}>
                <Play size={15} /> Start batch
              </Button>
            )}
          </div>
        </div>
        {run ? (
          <div className="mt-3">
            <div className="mb-1.5 flex items-center justify-between text-xs font-semibold" style={{ color: "var(--muted)" }}>
              <span>
                {run.done} / {run.total} images
              </span>
              <span className="tabular-nums">{progressPct}%</span>
            </div>
            <ProgressBar percent={progressPct} />
            {run.logs ? (
              <details className="mt-2">
                <summary className="cursor-pointer text-[11px] font-semibold" style={{ color: "var(--muted)" }}>
                  Run logs
                </summary>
                <pre className="code-block scroll-thin mt-2 max-h-40 whitespace-pre-wrap">{run.logs}</pre>
              </details>
            ) : null}
          </div>
        ) : null}
      </Card>

      <div className="grid gap-5 xl:grid-cols-[minmax(360px,420px)_1fr]">
        {/* Left: configuration */}
        <div className="flex flex-col gap-4">
          <Card className="p-4">
            <CardHeader
              icon={<ImageIcon size={17} />}
              title="Input images"
              subtitle="Upload, select, and re-run images without re-uploading."
            />
            <div className="mt-3">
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
                onUpload={handleUpload}
                onDelete={handleDelete}
                uploading={uploading}
                maxImages={maxImages}
              />
            </div>
          </Card>

          <Card className="p-4">
            <CardHeader
              icon={<Settings2 size={17} />}
              title="Categories"
              subtitle="Strict, hybrid, or free-form object expectations."
            />
            <div className="mt-3">
              <CategoryPanel value={category} onChange={(patch) => setCategory({ ...category, ...patch })} meta={meta} />
            </div>
          </Card>

          <Card className="p-4">
            <CardHeader
              icon={<ScanEye size={17} />}
              title="Detector / judge loop"
              subtitle="Rounds, scoring, temperature, concurrency."
            />
            <div className="mt-3">
              <PipelinePanel value={pipeline} onChange={(patch) => setPipeline({ ...pipeline, ...patch })} />
              <div className="mt-3 text-[11px]" style={{ color: "var(--muted)" }}>
                Prompt overrides come from the{" "}
                <a href="/prompts" className="font-semibold underline" style={{ color: "var(--accent)" }}>
                  Prompt Templates
                </a>{" "}
                tab ({settings.prompts.customize ? "custom prompts enabled" : "built-in prompts"}).
              </div>
            </div>
          </Card>

          <Card className="p-4">
            <CardHeader
              icon={<RefreshCw size={17} />}
              title="Preprocessing"
              subtitle="Resolution, contrast, grids, SoM, tiling, crop verify."
            />
            <div className="mt-3">
              <PreprocessingPanel value={prep} onChange={(patch) => setPrep({ ...prep, ...patch })} />
            </div>
          </Card>
        </div>

        {/* Right: results */}
        <div className="flex flex-col gap-4">
          <Card className="flex min-h-[300px] flex-col p-4">
            <CardHeader
              icon={<Layers size={17} />}
              title="Live results"
              subtitle={stems.length ? `${stems.length} image(s) in this run` : "Run a batch to populate results."}
              actions={
                <Badge tone={stems.length ? "accent" : "neutral"}>{stems.length} results</Badge>
              }
            />
            <div className="mt-3">
              {stems.length ? (
                <div className="scroll-thin grid max-h-[420px] grid-cols-2 gap-3 overflow-auto pr-1 sm:grid-cols-3 lg:grid-cols-4">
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
                          <img src={src} alt={stem} className="h-28 w-full object-cover" loading="lazy" />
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
                  description="Select images, tune the categories, then start a batch. Results appear here live over a streaming connection."
                />
              )}
            </div>
          </Card>

          <Card className="p-4">
            <CardHeader
              icon={<FileDown size={17} />}
              title="Run history"
              subtitle="Recent runs are reloaded from disk and stay openable."
              actions={
                <Button
                  variant="ghost"
                  className="!px-2 !py-1 text-xs"
                  onClick={() =>
                    void listRuns()
                      .then((res) => setHistory(res.runs))
                      .catch(() => undefined)
                  }
                >
                  <RefreshCw size={13} /> Refresh
                </Button>
              }
            />
            <div className="scroll-thin mt-3 flex max-h-[280px] flex-col gap-1.5 overflow-auto">
              {history.length ? (
                history.map((item) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setDetail(null);
                      setActiveStem(null);
                      void getRun(item.id)
                        .then((full) => setRun(full))
                        .catch(() => setRun(item));
                    }}
                    className="flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left transition-colors hover:opacity-90"
                    style={{
                      borderColor: run?.id === item.id ? "var(--accent)" : "var(--border)",
                      background: "var(--surface-2)",
                    }}
                  >
                    <div className="min-w-0">
                      <div className="truncate text-xs font-semibold" style={{ color: "var(--text)" }}>
                        run_{item.id}
                      </div>
                      <div className="text-[10px]" style={{ color: "var(--muted)" }}>
                        {item.total} images · {formatTime(item.finished_at || item.started_at)}
                      </div>
                    </div>
                    <Badge tone={item.status === "done" ? "ok" : item.status === "error" ? "danger" : "warn"}>
                      {item.status}
                    </Badge>
                  </button>
                ))
              ) : (
                <div className="py-3 text-center text-xs" style={{ color: "var(--muted)" }}>
                  No previous runs.
                </div>
              )}
            </div>
          </Card>
        </div>
      </div>

      <Modal
        open={detailOpen && !!detail}
        onClose={() => setDetailOpen(false)}
        title={
          <span className="flex items-center gap-2">
            <ScanEye size={16} style={{ color: "var(--accent)" }} />
            {detail?.stem}
          </span>
        }
        wide
      >
        {detailLoading || !detail ? (
          <Spinner label="Loading detection detail…" />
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
            <div className="flex w-full flex-col gap-3 lg:w-[300px]">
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

              <div className="scroll-thin flex max-h-[300px] flex-col gap-2 overflow-auto">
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
                  <summary className="flex cursor-pointer items-center justify-between gap-2 text-xs font-bold" style={{ color: "var(--text)" }}>
                    <span>Detections JSON · round {selectedRoundInfo.round}</span>
                  </summary>
                  <div className="mt-1.5 flex justify-end">
                    <Button
                      variant="ghost"
                      className="!px-2 !py-1 text-[11px]"
                      onClick={() =>
                        void copyText(
                          JSON.stringify(selectedRoundInfo.detections || [], null, 2),
                        ).then((ok) =>
                          toast(ok ? "Detections JSON copied." : "Copy blocked.", ok ? "success" : "error"),
                        )
                      }
                    >
                      <Copy size={12} /> Copy
                    </Button>
                  </div>
                  <pre className="code-block scroll-thin mt-1 max-h-44 overflow-auto whitespace-pre-wrap text-[11px]">
                    {JSON.stringify(selectedRoundInfo.detections || [], null, 2)}
                  </pre>
                </details>
              ) : null}

              <Button
                variant="ghost"
                onClick={() => {
                  const url = withToken(`/api/batch/runs/${run?.id}/download`);
                  const a = document.createElement("a");
                  a.href = url;
                  a.download = `batch_${run?.id}.zip`;
                  document.body.appendChild(a);
                  a.click();
                  a.remove();
                }}
              >
                <Download size={15} /> Download all results
              </Button>
            </div>
          </div>
        )}
      </Modal>
    </div>
  );
}
